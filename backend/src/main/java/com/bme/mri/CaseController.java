package com.bme.mri;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;
import java.util.Map;
import org.springframework.context.annotation.Profile;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 病例别名、影像、报告和复核备注。使用归档代替物理删除，保留原始模型输出。 */
@RestController
@Profile("cases")
@RequestMapping("/api")
public class CaseController {
    private final CaseStore store;
    private final CaseFiles files;
    private final ScanPreview preview;
    public CaseController(CaseStore store, CaseFiles files, ScanPreview preview) {
        this.store = store;
        this.files = files;
        this.preview = preview;
    }

    public record CaseForm(String alias, String notes) {}
    public record ReviewForm(String review) {}

    @ModelAttribute
    void noCache(HttpServletResponse response) {
        response.setHeader("Cache-Control", "no-store");
    }

    @ExceptionHandler(ResponseStatusException.class)
    ResponseEntity<?> error(ResponseStatusException e) {
        return ResponseEntity.status(e.getStatusCode()).body(Map.of("message", e.getReason()));
    }

    @ExceptionHandler(IOException.class)
    ResponseEntity<?> ioError() {
        return ResponseEntity.status(500).body(Map.of("message", "影像文件读写失败，请检查本地存储。"));
    }

    private String text(String input, int max, boolean required) {
        String value = input == null ? "" : input.strip();
        if ((required && value.isEmpty()) || value.length()>max)
            throw new ResponseStatusException(BAD_REQUEST, "请填写脱敏病例别名，并检查字段长度。");
        return value;
    }

    @GetMapping("/cases")
    public List<Map<String,Object>> list(@RequestParam(defaultValue="false") boolean archived,
            @RequestParam(defaultValue="") String q, @RequestParam(defaultValue="0") int page) {
        return store.list(archived, q.strip(), page);
    }

    @PostMapping("/cases")
    @ResponseStatus(CREATED)
    public Map<String,Object> create(@RequestBody CaseForm form) {
        return store.detail(store.create(text(form.alias(),64,true), text(form.notes(),500,false)));
    }

    @GetMapping("/cases/{id}")
    public Map<String,Object> detail(@PathVariable String id) {
        return store.detail(id);
    }

    @PutMapping("/cases/{id}")
    public Map<String,Object> edit(@PathVariable String id, @RequestBody CaseForm form) {
        store.update(id, text(form.alias(),64,true), text(form.notes(),500,false));
        return store.detail(id);
    }

    @PutMapping("/cases/{id}/archive")
    public Map<String,Object> archive(@PathVariable String id, @RequestParam boolean archived) {
        store.archive(id, archived);
        return store.detail(id);
    }

    // 文件校验、预处理先于入库，病例和首笔任务在同一事务中提交。
    @PostMapping(value="/cases/ai", consumes=MediaType.MULTIPART_FORM_DATA_VALUE)
    @ResponseStatus(ACCEPTED)
    public CaseFiles.Submission submitAi(@RequestParam(defaultValue="") String alias,
            @RequestParam(defaultValue="2d") String mode,
            @RequestParam("files") List<MultipartFile> parts) throws IOException {
        String label = text(alias, 64, false);
        if (parts.size() == 1) {
            try (var input = parts.get(0).getInputStream()) {
                return files.submit(null, label, input, mode);
            }
        }
        return BratsImport.withArray(parts, input -> files.submit(null, label, input, mode));
    }

    @PostMapping(value="/cases/{id}/scans", consumes=MediaType.APPLICATION_OCTET_STREAM_VALUE)
    @ResponseStatus(ACCEPTED)
    public Map<String,String> upload(@PathVariable String id, HttpServletRequest req) throws IOException {
        if (req.getContentLengthLong() > ModelGateway.MAX_BYTES)
            throw new ResponseStatusException(PAYLOAD_TOO_LARGE, "单个文件最多 48 MiB。");
        return queued(files.accept(id, req.getInputStream()));
    }

    @PostMapping(value="/cases/{id}/brats", consumes=MediaType.MULTIPART_FORM_DATA_VALUE)
    @ResponseStatus(ACCEPTED)
    public Map<String,String> brats(@PathVariable String id, @RequestParam("files") List<MultipartFile> parts) throws IOException {
        return queued(BratsImport.submit(id, parts, files));
    }

    @PostMapping("/cases/{id}/demo")
    @ResponseStatus(ACCEPTED)
    public Map<String,String> demo(@PathVariable String id, @RequestParam(defaultValue="2d") String mode) throws IOException {
        try (var input = Files.newInputStream(ModelGateway.demoPath())) {
            return queued(files.submit(id, "", input, mode).scan_id());
        }
    }

    @PostMapping("/cases/{id}/scans/{scan}/retry")
    @ResponseStatus(ACCEPTED)
    public Map<String,String> retry(@PathVariable String id, @PathVariable String scan) {
        store.retry(id, scan);
        return queued(scan);
    }

    private Map<String,String> queued(String scan) {
        return Map.of("scan_id",scan,"state","QUEUED");
    }

    @GetMapping("/cases/{id}/scans/{scan}/{kind:image|mask}")
    public ResponseEntity<FileSystemResource> download(@PathVariable String id, @PathVariable String scan,
                                                      @PathVariable String kind) {
        String name = store.file(id, scan, kind.equals("mask"));
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_OCTET_STREAM)
            .header("Content-Disposition", "attachment; filename=" + kind + "-" + name)
            .body(new FileSystemResource(files.read(name)));
    }

    @GetMapping("/cases/{id}/scans/{scan}/preview")
    public ResponseEntity<byte[]> preview(@PathVariable String id, @PathVariable String scan) throws IOException {
        var mask = files.read(store.file(id, scan, true));
        var image = files.read(store.file(id, scan, false));
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_OCTET_STREAM)
                .body(preview.render(image, mask));
    }

    @GetMapping("/reports/{scan}")
    public Map<String,Object> report(@PathVariable String scan) {
        return store.report(scan);
    }

    @PutMapping("/reports/{scan}/review")
    public Map<String,Object> review(@PathVariable String scan, @RequestBody ReviewForm form) {
        store.review(scan, text(form.review(),1000,false));
        return store.report(scan);
    }
}
