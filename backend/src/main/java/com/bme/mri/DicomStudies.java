package com.bme.mri;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Profile;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** DICOM 检查与旧推理任务隔离，按序列读取，原始文件不直接对外提供。 */
@RestController
@Profile("cases")
@RequestMapping("/api")
public class DicomStudies {
    private final Path root;
    private final CaseStore store;
    private final ObjectMapper json;
    private final Semaphore imports = new Semaphore(1);

    public DicomStudies(@Value("${mri.storage}") String storage, CaseStore store, ObjectMapper json) throws IOException {
        this.root = Files.createDirectories(Path.of(storage).toAbsolutePath()).toRealPath();
        this.store = store;
        this.json = json;
    }

    @PostMapping(value="/dicom/studies", consumes=MediaType.MULTIPART_FORM_DATA_VALUE)
    public Map<String,String> save(@RequestParam("files") MultipartFile[] files,
            @RequestParam(defaultValue="") String caseId, @RequestParam(defaultValue="") String alias,
            @RequestParam(defaultValue="") String notes) throws IOException {
        if ((!caseId.isEmpty() && !caseId.matches("[a-f0-9]{32}")) || alias.length()>64 || notes.length()>500)
            throw new ResponseStatusException(BAD_REQUEST, "请检查病例编号、别名和备注长度。");
        if (files.length < 1 || files.length > 2048)
            throw new ResponseStatusException(BAD_REQUEST, "一次请提交 1 到 2048 个文件。");
        if (!imports.tryAcquire()) throw new ResponseStatusException(TOO_MANY_REQUESTS, "正在处理其他检查，请稍后再试。");
        Path staged = null;
        try {
            staged = Files.createTempDirectory(root, ".incoming-");
            long bytes = 0;
            int i = 0;
            for (var file : files) {
                bytes += file.getSize();
                if (file.isEmpty() || file.getSize()>16*1024*1024 || bytes>512L*1024*1024)
                    throw new ResponseStatusException(PAYLOAD_TOO_LARGE, "单个文件须非空且不超过 16 MiB，检查限 512 MiB。");
                file.transferTo(staged.resolve((++i)+".dcm"));
            }
            var info = prepare(staged);
            String scan = CaseStore.id();
            staged = Files.move(staged, root.resolve(scan+".dicom"));
            String id = store.registerDicom(caseId, alias.strip(), notes.strip(), scan, info);
            staged = null;
            return Map.of("case_id",id, "scan_id",scan, "state","VIEWABLE");
        } finally {
            try {
                // 只清理本次新建且尚未入库的平面目录，绝不遍历链接。
                if (staged != null && root.equals(staged.getParent()) &&
                        Files.isDirectory(staged, LinkOption.NOFOLLOW_LINKS)) {
                    try (var children = Files.newDirectoryStream(staged)) {
                        for (Path child : children) Files.deleteIfExists(child);
                    }
                    Files.deleteIfExists(staged);
                }
            } finally {
                imports.release();
            }
        }
    }

    private JsonNode prepare(Path folder) throws IOException {
        Path cwd = Path.of("").toAbsolutePath();
        Path project = Files.isDirectory(cwd.resolve("model-service")) ? cwd : cwd.getParent();
        Path python = project.resolve("model-service/.venv").resolve(
                System.getProperty("os.name").startsWith("Windows") ? "Scripts/python.exe" : "bin/python");
        Process p = new ProcessBuilder(python.toString(), "-B", "-X", "utf8", "-m", "imaging.study", folder.toString())
            .directory(project.toFile()).redirectError(ProcessBuilder.Redirect.DISCARD).start();
        try {
            if (!p.waitFor(150, TimeUnit.SECONDS)) {
                p.destroyForcibly().waitFor();
                throw new ResponseStatusException(GATEWAY_TIMEOUT, "检查解析超时，请核对影像数量。");
            }
            try (var input = p.getInputStream()) {
                String data = new String(input.readNBytes(4096), StandardCharsets.UTF_8).strip();
                if (p.exitValue()==2) throw new ResponseStatusException(UNPROCESSABLE_ENTITY, data);
                if (p.exitValue()!=0) throw new ResponseStatusException(INTERNAL_SERVER_ERROR,
                        "解析器不可用，请检查 Python 环境和磁盘空间。");
                return json.readTree(data);
            }
        } catch (InterruptedException e) {
            p.destroyForcibly();
            Thread.currentThread().interrupt();
            throw new ResponseStatusException(SERVICE_UNAVAILABLE, "检查导入中断。");
        }
    }

    private ResponseEntity<FileSystemResource> read(String id, String scan, String name, MediaType type) {
        if (!id.matches("[a-f0-9]{32}") || !scan.matches("[a-f0-9]{32}") ||
                !store.file(id,scan,false).equals(scan+".dicom"))
            throw new ResponseStatusException(NOT_FOUND, "未找到对应的 DICOM 检查。");
        Path folder = root.resolve(scan+".dicom");
        Path file = folder.resolve(name);
        if (!Files.isDirectory(folder, LinkOption.NOFOLLOW_LINKS) || !Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS))
            throw new ResponseStatusException(NOT_FOUND, "找不到影像索引或序列。");
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).contentType(type)
                .body(new FileSystemResource(file));
    }

    @GetMapping("/cases/{id}/scans/{scan}/dicom")
    public ResponseEntity<FileSystemResource> index(@PathVariable String id, @PathVariable String scan) {
        return read(id,scan,"index.json",MediaType.APPLICATION_JSON);
    }

    @GetMapping("/cases/{id}/scans/{scan}/dicom/{series}")
    public ResponseEntity<FileSystemResource> pixels(@PathVariable String id, @PathVariable String scan,
                                                      @PathVariable int series) {
        return read(id,scan,series+".raw",MediaType.APPLICATION_OCTET_STREAM);
    }

    @ExceptionHandler(ResponseStatusException.class)
    public ResponseEntity<Map<String,String>> failure(ResponseStatusException e) {
        return ResponseEntity.status(e.getStatusCode()).body(Map.of("message", e.getReason()));
    }
}
