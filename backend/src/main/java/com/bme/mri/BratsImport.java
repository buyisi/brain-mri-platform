package com.bme.mri;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 同一检查一次提交。只存预处理后的输入，原始 NIfTI 在临时目录中使用。 */
final class BratsImport {
    private static final Pattern FILE = Pattern.compile(
        "(BraTS-GLI-[0-9]+-[0-9]+)-(t1n|t1c|t2w|t2f|seg)\\.nii(\\.gz)?", Pattern.CASE_INSENSITIVE);
    private static final Semaphore SLOT = new Semaphore(1);

    static String submit(String id, List<MultipartFile> parts, CaseFiles files) throws IOException {
        return withArray(parts, input -> files.accept(id, input));
    }

    @FunctionalInterface
    interface ArrayConsumer<T> {
        T accept(java.io.InputStream input) throws IOException;
    }

    // 临时分割和病例存档共用同一套配准网格校验及预处理，临时任务不创建病例。
    static <T> T withArray(List<MultipartFile> parts, ArrayConsumer<T> consumer) throws IOException {
        if (!SLOT.tryAcquire())
            throw new ResponseStatusException(TOO_MANY_REQUESTS, "另一组 NIfTI 正在处理，请稍后重试。");
        try {
            Path dir = Files.createTempDirectory("brats-import-");
            try {
                stage(parts, dir);
                preprocess(dir);
                try (var input = Files.newInputStream(dir.resolve("input.npz"))) {
                    return consumer.accept(input);
                }
            } finally {
                try (var children = Files.list(dir)) {
                    for (Path path : children.toList()) Files.deleteIfExists(path);
                }
                Files.deleteIfExists(dir);
            }
        } finally {
            SLOT.release();
        }
    }

    static void stage(List<MultipartFile> parts, Path dir) throws IOException {
        if (parts.size() < 4 || parts.size() > 5)
            throw new ResponseStatusException(BAD_REQUEST, "请选同次检查的 t1n、t1c、t2w、t2f，可加 seg。");
        Set<String> seen = new HashSet<>();
        String exam = null;
        long total = 0;
        for (var part : parts) {
            total += part.getSize();
            if (total >= 192L*1024*1024)
                throw new ResponseStatusException(PAYLOAD_TOO_LARGE, "每组 NIfTI 须小于 192 MiB。");
            var m = FILE.matcher(String.valueOf(part.getOriginalFilename()));
            if (!m.matches() || part.isEmpty() || part.getSize() > 64L*1024*1024)
                throw new ResponseStatusException(BAD_REQUEST, "请用 BraTS GLI 原始文件名，单个文件不超过 64 MiB。");
            if (exam != null && !exam.equalsIgnoreCase(m.group(1)))
                throw new ResponseStatusException(BAD_REQUEST, "不要混合不同患者或不同时间点。");
            exam = m.group(1);
            String key = m.group(2).toLowerCase(Locale.ROOT);
            if (!seen.add(key))
                throw new ResponseStatusException(BAD_REQUEST, "同一模态只能上传一次。");
            // 不使用浏览器提供的文件路径，在隔离的临时目录内按验证后的通道名保存。
            String name = "exam-" + key + (m.group(3)==null ? ".nii" : ".nii.gz");
            try (var input = part.getInputStream()) {
                Files.copy(input, dir.resolve(name));
            }
        }
        if (!seen.containsAll(Set.of("t1n","t1c","t2w","t2f")))
            throw new ResponseStatusException(BAD_REQUEST, "需要 t1n、t1c、t2w 和 t2f 四个模态。");
    }

    private static void preprocess(Path dir) throws IOException {
        Path root = Path.of("").toAbsolutePath();
        if (!Files.isDirectory(root.resolve("model-service"))) root = root.getParent();
        Path python = root.resolve("model-service/.venv").resolve(
                System.getProperty("os.name").startsWith("Windows") ? "Scripts/python.exe" : "bin/python");
        Process worker = new ProcessBuilder(python.toString(), "-X", "utf8",
            "-m", "preprocessing.upload", dir.toString()).directory(root.toFile())
            .redirectError(ProcessBuilder.Redirect.DISCARD).start();
        try {
            if (!worker.waitFor(120, TimeUnit.SECONDS))
                throw new ResponseStatusException(GATEWAY_TIMEOUT, "预处理超时，请一次只选一组检查。");
            if (worker.exitValue()==2) {
                String reason = new String(worker.getInputStream().readNBytes(1024),StandardCharsets.UTF_8).strip();
                throw new ResponseStatusException(UNPROCESSABLE_ENTITY, reason);
            }
            if (worker.exitValue()!=0)
                throw new ResponseStatusException(SERVICE_UNAVAILABLE, "预处理不可用，请检查 SimpleITK 依赖和服务环境。");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ResponseStatusException(SERVICE_UNAVAILABLE, "预处理已中断。");
        } finally {
            if (worker.isAlive()) worker.destroyForcibly();
        }
    }
}
