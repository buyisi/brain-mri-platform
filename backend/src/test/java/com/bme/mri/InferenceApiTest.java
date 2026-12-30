package com.bme.mri;

import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/** 用随机本地端口检查 Java 到模型服务的 HTTP 契约，避免占用日常的 8000 端口。 */
class InferenceApiTest {
    private HttpServer server;
    private MockMvc api;
    private final AtomicReference<byte[]> uploaded = new AtomicReference<>();
    private static final String JOB = "f".repeat(32);
    private static final byte[] MASK = {'P', 'K', 3, 4, 1};

    @BeforeEach void setup() throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/inference/jobs", exchange -> {
            boolean submit = exchange.getRequestMethod().equals("POST");
            if (submit) uploaded.set(exchange.getRequestBody().readAllBytes());
            boolean mask = exchange.getRequestURI().getPath().equals("/inference/jobs/"+JOB+"/mask");
            byte[] response = mask ? MASK : ("{\"id\":\""+JOB+"\"}").getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(submit ? 202 : mask ? 200 : 404, response.length);
            try (var stream = exchange.getResponseBody()) { stream.write(response); }
        });
        server.start();
        var gateway = new ModelGateway("http://127.0.0.1:" + server.getAddress().getPort());
        api = MockMvcBuilders.standaloneSetup(new InferenceController(gateway)).build();
    }

    @AfterEach void stop() { if (server != null) server.stop(0); }

    @Test void preservesUploadedBytesAndAcceptedStatus() throws Exception {
        api.perform(post("/api/inference/jobs").contentType(MediaType.APPLICATION_OCTET_STREAM)
                .content(MASK)).andExpect(status().isAccepted());
        assertArrayEquals(MASK, uploaded.get());
    }

    @Test void rejectsEmptyUploadWithoutCallingModel() throws Exception {
        api.perform(post("/api/inference/jobs").contentType(MediaType.APPLICATION_OCTET_STREAM))
                .andExpect(status().isBadRequest());
        assertNull(uploaded.get());
    }

    @Test void returnsAnUncachedDownloadForTheRequestedJob() throws Exception {
        api.perform(get("/api/inference/jobs/{id}/mask",JOB)).andExpect(status().isOk())
                .andExpect(header().string("Cache-Control","no-store"))
                .andExpect(content().contentType(MediaType.APPLICATION_OCTET_STREAM))
                .andExpect(content().bytes(MASK));
    }

    @Test void preservesModelErrors() throws Exception {
        api.perform(get("/api/inference/jobs/{id}",JOB)).andExpect(status().isNotFound());
    }
}
