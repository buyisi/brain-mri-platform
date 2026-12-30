package com.bme.mri;

import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Map;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/** 本机显式准备的只读教学片。只提供解析后的灰度与显示参数，不暴露上传目录。 */
@RestController
public class TeachingStudy {
    private final Path sample;

    public TeachingStudy() {
        Path root = Path.of("").toAbsolutePath();
        if (Files.isDirectory(root.resolve("src/main/java"))) root = root.getParent();
        sample = root.resolve("outputs/reading/head-mri.bin");
    }

    @GetMapping("/api/dicom/teaching/availability")
    public ResponseEntity<Map<String,Boolean>> availability() {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore())
                .body(Map.of("available", Files.isRegularFile(sample, LinkOption.NOFOLLOW_LINKS)));
    }

    @GetMapping("/api/dicom/teaching")
    public ResponseEntity<FileSystemResource> read() {
        if (!Files.isRegularFile(sample, LinkOption.NOFOLLOW_LINKS)) return ResponseEntity.notFound().build();
        return ResponseEntity.ok().cacheControl(CacheControl.noStore())
                .contentType(MediaType.APPLICATION_OCTET_STREAM).body(new FileSystemResource(sample));
    }
}
