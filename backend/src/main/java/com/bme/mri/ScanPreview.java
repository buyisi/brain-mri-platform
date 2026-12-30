package com.bme.mri;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import org.springframework.context.annotation.Profile;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 每次打开检查只解码一次，切片和透明度切换在浏览器中完成。 */
@Component
@Profile("cases")
public class ScanPreview {
    // 192 层 × 224² 像素 × (4 + 5/8) 字节（灰度、WT 和两份两位分区），加上层号和计数。
    private static final int LIMIT = 44 * 1024 * 1024;
    private final Semaphore slots = new Semaphore(2);

    public byte[] render(Path image, Path mask) throws IOException {
        if (!slots.tryAcquire()) throw new ResponseStatusException(TOO_MANY_REQUESTS, "正在加载其他检查，请稍后重试。");
        Process process = null;
        try {
            Path cwd = Path.of("").toAbsolutePath();
            Path root = Files.isDirectory(cwd.resolve("model-service")) ? cwd : cwd.getParent();
            Path dir = root.resolve("model-service");
            Path python = dir.resolve(System.getProperty("os.name").startsWith("Windows")
                    ? ".venv/Scripts/python.exe" : ".venv/bin/python");
            // 文件名仅来自数据库，经 CaseFiles 验证。此处没有客户端传入的命令或磁盘路径。
            process = new ProcessBuilder(python.toString(), "-X", "utf8", dir.resolve("preview.py").toString(),
                    image.toString(), mask.toString()).redirectError(ProcessBuilder.Redirect.DISCARD).start();
            Process running = process;
            running.onExit().orTimeout(45, TimeUnit.SECONDS).exceptionally(ex -> {
                running.destroyForcibly();
                return null;
            });
            try (var out = process.getInputStream()) {
                byte[] data = out.readNBytes(LIMIT + 1);
                if (data.length > LIMIT || process.waitFor() != 0 || data.length < 4)
                    throw new ResponseStatusException(UNPROCESSABLE_ENTITY, "无法解码影像或预测掩码，请检查存档和层号。");
                return data;
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ResponseStatusException(SERVICE_UNAVAILABLE, "读取已中断。");
        } finally {
            if (process != null && process.isAlive()) process.destroyForcibly();
            slots.release();
        }
    }
}
