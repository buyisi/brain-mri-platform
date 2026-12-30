package com.bme.mri;

import jakarta.servlet.http.HttpServletRequest;
import java.io.IOException;
import java.io.InputStream;
import java.net.http.HttpTimeoutException;
import java.nio.file.Files;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Semaphore;
import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

/** Vue 访问 Java，Java 将影像交给 FastAPI，再通过任务编号查询进度和结果。 */
@RestController
@RequestMapping("/api/inference")
public class InferenceController {
    private final Semaphore uploads = new Semaphore(2);
    private final ModelGateway model;

    public InferenceController(ModelGateway model) {
        this.model = model;
    }

    @GetMapping("/info")
    public ResponseEntity<?> info() {
        return forward("/info", null);
    }

    @PostMapping("/demo")
    public ResponseEntity<?> demo() {
        try (var input = Files.newInputStream(ModelGateway.demoPath())) {
            return submit(input);
        } catch (org.springframework.web.server.ResponseStatusException ex) {
            return error(ex.getStatusCode().value(), ex.getReason());
        } catch (IOException ex) {
            return error(500, "无法读取本地示例，请检查预处理输出。");
        }
    }

    @PostMapping(value="/jobs", consumes=MediaType.APPLICATION_OCTET_STREAM_VALUE)
    public ResponseEntity<?> upload(HttpServletRequest request) throws IOException {
        if (request.getContentLengthLong() > ModelGateway.MAX_BYTES) return error(413, "影像文件最多 48 MiB。");
        return submit(request.getInputStream());
    }

    @PostMapping(value="/brats", consumes=MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> brats(@RequestParam("files") List<MultipartFile> files) {
        try {
            return BratsImport.withArray(files, this::submit);
        } catch (ResponseStatusException e) {
            return error(e.getStatusCode().value(), e.getReason());
        } catch (IOException e) {
            return error(500, "无法处理 NIfTI，请检查本机预处理环境及临时目录。");
        }
    }

    private ResponseEntity<?> submit(InputStream stream) throws IOException {
        if (!uploads.tryAcquire()) return error(429, "提交中的任务过多，请稍后再试。");
        try {
            byte[] input = stream.readNBytes(ModelGateway.MAX_BYTES + 1);
            if (input.length > ModelGateway.MAX_BYTES) return error(413, "影像文件最多 48 MiB。");
            if (input.length == 0) return error(400, "影像文件为空。");
            return forward("/jobs?evaluate=true", input);
        } finally {
            uploads.release();
        }
    }

    @GetMapping("/jobs/{id:[a-f0-9]{32}}")
    public ResponseEntity<?> status(@PathVariable String id) {
        return forward("/jobs/" + id, null);
    }

    @GetMapping("/jobs/{id:[a-f0-9]{32}}/slices/{index}")
    public ResponseEntity<?> frame(@PathVariable String id, @PathVariable int index) {
        return forward("/jobs/" + id + "/slices/" + index, null);
    }

    @GetMapping("/jobs/{id:[a-f0-9]{32}}/mask")
    public ResponseEntity<?> mask(@PathVariable String id) {
        return forward("/jobs/" + id + "/mask", null);
    }

    private ResponseEntity<?> forward(String path, byte[] input) {
        try {
            var result = model.call(path, input);
            var reply = ResponseEntity.status(result.statusCode()).cacheControl(CacheControl.noStore());
            if (path.endsWith("/mask") && result.statusCode() == 200) {
                return reply.contentType(MediaType.APPLICATION_OCTET_STREAM)
                    .header("Content-Disposition", "attachment; filename=prediction.npz").body(result.body());
            }
            return reply.contentType(MediaType.APPLICATION_JSON).body(result.body());
        } catch (HttpTimeoutException ex) {
            return error(504, "模型服务响应超时，请稍后重试。");
        } catch (IOException ex) {
            return error(503, "无法连接模型服务，请检查 FastAPI 是否已启动。");
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            return error(503, "模型请求已中断。");
        }
    }

    private ResponseEntity<?> error(int code, String message) {
        return ResponseEntity.status(code).cacheControl(CacheControl.noStore()).body(Map.of("message", message));
    }
}
