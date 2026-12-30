package com.bme.mri;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

// 启动内嵌 Web 服务器，自动发现同一包下的控制器。
@SpringBootApplication
public class MriApplication {
    public static void main(String[] args) {
        SpringApplication.run(MriApplication.class, args);
    }
}
