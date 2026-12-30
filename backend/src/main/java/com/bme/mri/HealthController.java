package com.bme.mri;

import java.util.Map;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class HealthController {
    // 只检查 Java 自身，Python 暂停时仍能独立响应。
    @GetMapping("/api/health")
    public Map<String, String> health() {
        return Map.of("service", "backend", "status", "up");
    }
}
