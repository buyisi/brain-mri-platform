package com.bme.mri;

import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import org.springframework.http.CacheControl;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.MultipartFile;

/** 开发期一次性阅片入口。Java 管理上传，pydicom 通过本地管道转换，结果不写入病例库。 */
@RestController
@RequestMapping("/api/dicom")
public class DicomController {
    private final Semaphore slots = new Semaphore(1);

    @GetMapping("/demo")
    public ResponseEntity<?> demo() {
        return convert(List.of(), true);
    }

    @PostMapping(value = "/open", consumes = "multipart/form-data")
    public ResponseEntity<?> open(@RequestParam("files") List<MultipartFile> files,
                                  jakarta.servlet.http.HttpServletRequest request) {
        // 综合平台同时接收更大的 NIfTI，DICOM 保留原有上传上限。
        if (request.getContentLengthLong() > 128L*1024*1024 ||
                files.stream().anyMatch(f -> f.getSize() > 16L*1024*1024) ||
                files.stream().mapToLong(MultipartFile::getSize).sum() > 128L*1024*1024)
            return error(413, "DICOM 每个文件最多 16 MiB，整次最多 128 MiB。");
        if (files.isEmpty() || files.size() > 512 || files.stream().anyMatch(MultipartFile::isEmpty)) {
            return error(400, "请选择 1 至 512 个非空 DICOM 文件。");
        }
        return convert(files, false);
    }

    private ResponseEntity<?> convert(List<MultipartFile> files, boolean demo) {
        if (!slots.tryAcquire()) {
            return error(429, "正在处理另一组影像，请稍后重试。");
        }
        Process worker = null;
        try {
            Path dir = Path.of("").toAbsolutePath();
            Path root = Files.isDirectory(dir.resolve("imaging")) ? dir : dir.getParent();
            String executable = System.getProperty("os.name").startsWith("Windows")
                    ? "Scripts/python.exe" : "bin/python";
            Path python = root.resolve("model-service/.venv").resolve(executable);
            // 命令仅由项目固定路径构成。客户端提供的文件名不进入命令行。
            ProcessBuilder builder = new ProcessBuilder(python.toString(), "-X", "utf8",
                    root.resolve("imaging/dicom_reader.py").toString());
            if (demo) {
                builder.command().add("--demo");
            }
            worker = builder.redirectError(ProcessBuilder.Redirect.DISCARD).start();
            AtomicBoolean timeout = new AtomicBoolean(false);
            Process running = worker;
            worker.onExit().orTimeout(60, TimeUnit.SECONDS).exceptionally(ex -> {
                timeout.set(true);
                running.destroyForcibly();
                return null;
            });
            // 输入采用大端长度前缀。错误时解析器可能提前退出，优先读取它给出的错误原因。
            try (var stream = new DataOutputStream(worker.getOutputStream())) {
                for (var file : files) {
                    stream.writeInt(Math.toIntExact(file.getSize()));
                    try (var input = file.getInputStream()) {
                        input.transferTo(stream);
                    }
                }
            } catch (IOException ex) {
                if (!worker.waitFor(2, TimeUnit.SECONDS) || worker.exitValue() == 0) {
                    return error(500, "影像传输中断，请重新导入。");
                }
            }
            byte[] result;
            try (var output = worker.getInputStream()) {
                result = output.readAllBytes();
            }
            int exit = worker.waitFor();
            if (timeout.get()) {
                return error(504, "解析超时，请分序列导入。");
            }
            if (exit == 2 && result.length > 0) {
                return error(422, new String(result, StandardCharsets.UTF_8));
            }
            if (exit != 0 || result.length < 4) {
                return error(500, "解析失败，请检查 Python 环境和 imaging 目录。");
            }
            return ResponseEntity.ok().cacheControl(CacheControl.noStore())
                    .contentType(org.springframework.http.MediaType.APPLICATION_OCTET_STREAM).body(result);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            return error(503, "读取已中断。");
        } catch (IOException ex) {
            return error(500, "无法调用本地解析器，请检查项目虚拟环境。");
        } finally {
            if (worker != null && worker.isAlive()) {
                worker.destroyForcibly();
            }
            slots.release();
        }
    }

    private ResponseEntity<?> error(int code, String message) {
        return ResponseEntity.status(code).cacheControl(CacheControl.noStore()).body(Map.of("message", message));
    }
}

@RestControllerAdvice
class UploadErrorHandler {
    @ExceptionHandler(MaxUploadSizeExceededException.class)
    ResponseEntity<?> tooLarge() {
        return ResponseEntity.status(413).body(Map.of("message", "超出上传限制。DICOM 单个 16 MiB、总计 128 MiB，BraTS 单个 64 MiB、总计 192 MiB。"));
    }
}
