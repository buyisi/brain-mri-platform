package com.bme.mri;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;

/** 临时推理和持久病例共用同一个本机 FastAPI 客户端。 */
@Component
public class ModelGateway {
    static final int MAX_BYTES = 48 * 1024 * 1024;
    private final HttpClient client = HttpClient.newBuilder()
        .connectTimeout(Duration.ofSeconds(4)).version(HttpClient.Version.HTTP_1_1).build();
    private final String service;

    public ModelGateway(@Value("${mri.model-url:http://127.0.0.1:8000}") String modelUrl) {
        this.service = modelUrl + "/inference";
    }

    static Path demoPath() throws IOException {
        Path root = Path.of("").toAbsolutePath();
        if (Files.isDirectory(root.resolve("src/main/java"))) root = root.getParent();
        Path folder = root.resolve("outputs/step3/test");
        var missing = new ResponseStatusException(HttpStatus.NOT_FOUND, "请先完成第 3 步，准备测试示例。");
        if (!Files.isDirectory(folder)) throw missing;
        try (var files = Files.list(folder)) {
            return files.filter(p -> p.getFileName().toString().matches("case-[0-9]+[.]npz"))
                .filter(p -> !Files.isSymbolicLink(p) && Files.isRegularFile(p))
                .sorted().findFirst().orElseThrow(() -> missing);
        }
    }

    HttpResponse<byte[]> call(String path, byte[] data) throws IOException, InterruptedException {
        var builder = HttpRequest.newBuilder(URI.create(service + path)).timeout(Duration.ofSeconds(45));
        if (data != null) builder.header("Content-Type", "application/octet-stream")
            .POST(HttpRequest.BodyPublishers.ofByteArray(data));
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofByteArray());
    }
}
