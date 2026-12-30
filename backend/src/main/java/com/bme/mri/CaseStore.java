package com.bme.mri;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.springframework.context.annotation.Profile;
import org.springframework.dao.EmptyResultDataAccessException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 每个病例允许多次检查，保留历史报告。病例状态跟随最近一次提交。 */
@Service
@Profile("cases")
public class CaseStore {
    private final JdbcTemplate db;
    static final String SCAN = "SELECT id,case_id,state,size_bytes,completed,total,message,created_at,updated_at FROM mri_scan";
    public CaseStore(JdbcTemplate db) { this.db = db; }
    static String id() { return UUID.randomUUID().toString().replace("-", ""); }

    private Map<String,Object> one(String sql, Object... args) {
        try {
            return db.queryForMap(sql, args);
        } catch (EmptyResultDataAccessException ex) {
            throw new ResponseStatusException(NOT_FOUND, "未找到对应的病例、检查或报告。");
        }
    }

    public List<Map<String,Object>> list(boolean archived, String query, int page) {
        if (query.length() > 64 || page < 0 || page > 100000)
            throw new ResponseStatusException(BAD_REQUEST, "查询条件无效。");
        return db.queryForList("""
            SELECT id,alias,state,archived,latest_scan,created_at,updated_at
              FROM mri_case WHERE archived=? AND (LOCATE(?,alias)>0 OR LOCATE(?,id)>0)
              ORDER BY updated_at DESC,id LIMIT 50 OFFSET ?
            """, archived, query, query, page * 50);
    }

    @Transactional(readOnly=true)
    public Map<String,Object> detail(String id) {
        var record = one("SELECT * FROM mri_case WHERE id=?", id);
        record.put("scans", db.queryForList(SCAN + " WHERE case_id=? ORDER BY created_at DESC,id", id));
        return record;
    }

    @Transactional
    public String create(String alias, String notes) {
        String id = id();
        db.update("INSERT INTO mri_case (id,alias,notes) VALUES (?,?,?)", id, alias, notes);
        return id;
    }

    private void editable(String id, boolean idle) {
        var c = one("SELECT state,archived FROM mri_case WHERE id=? FOR UPDATE", id);
        if (Boolean.TRUE.equals(c.get("archived")))
            throw new ResponseStatusException(CONFLICT, "请先恢复归档病例。");
        if (idle && List.of("QUEUED","RUNNING").contains(c.get("state")))
            throw new ResponseStatusException(CONFLICT, "该病例还有未结束的推理。");
    }

    @Transactional
    public void update(String id, String alias, String notes) {
        editable(id, false);
        db.update("UPDATE mri_case SET alias=?,notes=? WHERE id=?", alias, notes, id);
    }

    @Transactional
    public void archive(String id, boolean archived) {
        if (archived) editable(id, true);
        else one("SELECT id FROM mri_case WHERE id=? FOR UPDATE", id);
        db.update("UPDATE mri_case SET archived=? WHERE id=?", archived, id);
    }

    @Transactional
    public String registerDicom(String id, String alias, String notes, String scan, JsonNode info) {
        if (id.isEmpty()) {
            id = create(alias.isBlank() ? "脑部 MRI · " + scan.substring(0, 8) : alias, notes);
        } else {
            editable(id, true);
            var previous = db.queryForList("SELECT study_key,patient_key FROM mri_dicom WHERE case_id=?", id);
            if (previous.isEmpty())
                throw new ResponseStatusException(CONFLICT, "旧病例缺少可核对的 DICOM 身份信息，请新建病例。");
            for (var row : previous) {
                if (row.get("study_key").equals(info.get("studyKey").asText()))
                    throw new ResponseStatusException(CONFLICT, "该病例已保存这次检查，请直接阅片。");
                if (info.get("patientKey").asText().isEmpty() || !row.get("patient_key").equals(info.get("patientKey").asText()))
                    throw new ResponseStatusException(CONFLICT, "患者编号缺失或不同，无法追加到该病例。");
            }
        }
        db.update("""
            INSERT INTO mri_scan (id,case_id,image_path,size_bytes,state,total,message)
            VALUES (?,?,?,?,'VIEWABLE',?,?)
            """, scan, id, scan+".dicom", info.get("size").asLong(), info.get("total").asInt(), info.get("message").asText());
        db.update("INSERT INTO mri_dicom (scan_id,case_id,study_key,patient_key) VALUES (?,?,?,?)",
            scan,id,info.get("studyKey").asText(),info.get("patientKey").asText());
        db.update("UPDATE mri_case SET state='VIEWABLE',latest_scan=? WHERE id=?", scan,id);
        return id;
    }

    @Transactional
    public String createWithScan(String alias, String scan, String file, long bytes) {
        var id = create(alias.isBlank() ? "AI 分割 · " + scan.substring(0, 8) : alias, "");
        enqueue(id, scan, file, bytes);
        return id;
    }

    @Transactional
    public void enqueue(String id, String scan, String file, long bytes) {
        editable(id, true);
        db.update("INSERT INTO mri_scan (id,case_id,image_path,size_bytes) VALUES (?,?,?,?)",
                  scan, id, file, bytes);
        db.update("UPDATE mri_case SET state='QUEUED',latest_scan=? WHERE id=?", scan, id);
    }

    @Transactional
    public void retry(String id, String scan) {
        editable(id, true);
        int rows = db.update("""
            UPDATE mri_scan SET state='QUEUED',job_id=NULL,completed=0,total=0,message=NULL
             WHERE id=? AND case_id=? AND state='FAILED'
            """, scan, id);
        if (rows != 1) throw new ResponseStatusException(CONFLICT, "仅可重试本病例的失败任务。");
        db.update("UPDATE mri_case SET state='QUEUED',latest_scan=? WHERE id=?", scan, id);
    }

    public String file(String id, String scan, boolean mask) {
        var row = one("SELECT image_path,mask_path FROM mri_scan WHERE case_id=? AND id=?", id, scan);
        String path = (String)row.get(mask ? "mask_path" : "image_path");
        if (path == null) throw new ResponseStatusException(CONFLICT, "预测尚未完成。");
        return path;
    }

    public Map<String,Object> report(String scan) {
        var report = one("""
            SELECT r.*,s.total,s.case_id,c.alias,o.reference_source,o.reference_voxels,o.overlap_voxels
              FROM mri_report r JOIN mri_scan s ON r.scan_id=s.id JOIN mri_case c ON s.case_id=c.id
              LEFT JOIN mri_report_overlap o ON o.scan_id=r.scan_id
              WHERE r.scan_id=?
            """, scan);
        if (report.get("overlap_voxels") instanceof Number overlap
                && report.get("reference_voxels") instanceof Number reference) {
            long predicted = ((Number)report.get("foreground")).longValue();
            if (predicted > 0) report.put("precision", overlap.doubleValue() / predicted);
            if (reference.longValue() > 0) report.put("recall", overlap.doubleValue() / reference.longValue());
        }
        return report;
    }

    @Transactional
    public void review(String scan, String note) {
        editable((String)report(scan).get("case_id"), false);
        db.update("UPDATE mri_report SET review=? WHERE scan_id=?", note, scan);
    }

    // 本地单实例在重启时重新提交未完成任务，已完成记录不会被覆盖。
    @Transactional
    public void recover() {
        db.update("UPDATE mri_scan SET state='QUEUED',job_id=NULL,completed=0,total=0 WHERE state='RUNNING'");
        db.update("UPDATE mri_case SET state='QUEUED' WHERE state='RUNNING'");
    }

    public record Work(String id, String file) {}

    @Transactional
    public Work claim() {
        var rows = db.query("""
            SELECT id,image_path FROM mri_scan WHERE state='QUEUED'
            ORDER BY created_at,id LIMIT 1 FOR UPDATE
            """, (r,i) -> new Work(r.getString("id"),r.getString("image_path")));
        if (rows.isEmpty()) return null;
        Work w = rows.get(0);
        db.update("UPDATE mri_scan SET state='RUNNING' WHERE id=?", w.id());
        db.update("UPDATE mri_case SET state='RUNNING' WHERE latest_scan=?", w.id());
        return w;
    }

    public void progress(String id, String job, int completed, int total) {
        db.update("UPDATE mri_scan SET job_id=?,completed=?,total=? WHERE id=? AND state='RUNNING'",
                  job, completed, total, id);
    }

    @Transactional
    public void fail(String id, String message) {
        int n = db.update("UPDATE mri_scan SET state='FAILED',message=? WHERE id=? AND state='RUNNING'",
                          message, id);
        if (n == 1) db.update("UPDATE mri_case SET state='FAILED' WHERE latest_scan=?", id);
    }

    @Transactional
    public void finish(String id, String file, JsonNode r) {
        JsonNode ref = r.path("reference");
        boolean scored = "scored".equals(ref.path("state").asText());
        String finding = r.path("foreground").asLong() == 0
            ? "本次模型没有输出前景。结果不能用于排除异常。"
            : "模型在 %d 层输出前景，共 %d 个体素。预测面积最大层 Z = %d，建议对照原图复核。"
                .formatted(r.path("positive_slices").asInt(), r.path("foreground").asLong(),
                           r.path("peak_z").asInt());
        int n = db.update("""
            UPDATE mri_scan SET state='COMPLETED',mask_path=?,completed=?,total=?
             WHERE id=? AND state='RUNNING'
            """, file, r.get("total").asInt(), r.get("total").asInt(), id);
        if (n != 1) throw new IllegalStateException("任务状态已变化。");
        db.update("""
            INSERT INTO mri_report (scan_id,model,epoch,threshold,foreground,positive_slices,
              peak_z,peak_pixels,seconds,reference_state,dice,iou,conclusion)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, id, r.get("model").asText(), r.get("epoch").asInt(), r.get("threshold").asDouble(),
            r.get("foreground").asLong(), r.get("positive_slices").asInt(), r.get("peak_z").asInt(),
            r.get("peak_pixels").asInt(), r.get("seconds").asDouble(), ref.path("state").asText("absent"),
            scored ? ref.get("dice").asDouble() : null, scored ? ref.get("iou").asDouble() : null,
            finding + " 仅供学习与辅助展示，不用于临床诊断。");
        if (ref.hasNonNull("source")) {
            db.update("""
                INSERT INTO mri_report_overlap (scan_id,reference_source,reference_voxels,overlap_voxels)
                VALUES (?,?,?,?)
                """, id, ref.path("source").asText(),
                scored ? ref.get("reference_voxels").asLong() : null,
                scored ? ref.get("overlap_voxels").asLong() : null);
        }
        db.update("UPDATE mri_case SET state='COMPLETED' WHERE latest_scan=?", id);
    }
}
