package com.bme.mri;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Files;
import java.time.Duration;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.annotation.Profile;
import org.springframework.context.event.EventListener;
import org.springframework.scheduling.annotation.EnableScheduling;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/** MySQL 持久队列，单实例串行处理。网络和 GPU 等待均不占用数据库事务。 */
@Component
@EnableScheduling
@Profile("cases")
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="mri.worker", matchIfMissing=true, havingValue="true")
public class CaseWorker {
    private final Logger log = LoggerFactory.getLogger(CaseWorker.class);
    private final CaseStore store;
    private final CaseFiles files;
    private final ModelGateway model;
    private final ObjectMapper json;
    private volatile boolean ready;

    public CaseWorker(CaseStore store, CaseFiles files, ModelGateway model, ObjectMapper json) {
        this.store = store;
        this.files = files;
        this.model = model;
        this.json = json;
    }

    @EventListener(ApplicationReadyEvent.class)
    public void recover() {
        store.recover();
        ready = true;
    }

    @Scheduled(fixedDelay=500)
    public void process() {
        if (!ready) return;
        var work = store.claim();
        if (work == null) return;
        try {
            infer(work);
        } catch (InterruptedException e) {
            // 关闭过程中保留 RUNNING，下一次启动自动恢复。
            Thread.currentThread().interrupt();
        } catch (Exception e) {
            log.warn("Case inference failed for {} ({})", work.id(), e.getClass().getSimpleName());
            store.fail(work.id(), "推理或保存失败，请检查模型服务和本地文件，然后重试。");
        }
    }

    private void infer(CaseStore.Work work) throws IOException, InterruptedException {
        String id = work.id();
        byte[] data = Files.readAllBytes(files.read(work.file()));
        String mode = work.file().contains("-multiclass.") ? "multiclass" :
                      work.file().contains("-compare.") ? "compare" :
                      work.file().contains("-25d.") ? "25d" : "2d";
        long deadline = System.nanoTime() + Duration.ofMinutes(5).toNanos();
        String job = null;
        // 启动时 Python 可能仍在加载权重。仅在连接未建立或明确拒绝时重试提交。
        for (int attempt=0; attempt<30 && job==null; attempt++) {
            try {
                var res = model.call("/jobs?evaluate=true&mode=" + mode, data);
                if (res.statusCode() == 202) {
                    job = json.readTree(res.body()).path("id").asText();
                    if (!job.matches("[a-f0-9]{32}")) throw new IOException("任务编号无效");
                } else if (res.statusCode()!=429 && res.statusCode()!=503) {
                    throw new IOException("服务拒绝提交");
                }
            } catch (java.net.ConnectException notReady) {
                // 等待本机服务启动。
            }
            if (job==null) Thread.sleep(1000);
        }
        if (job == null) throw new IOException("模型服务未就绪");
        String path = "/jobs/" + job;
        int last = -1;
        while (System.nanoTime() < deadline) {
            var res = model.call(path, null);
            if (res.statusCode() != 200) throw new IOException("无法获取任务");
            JsonNode r = json.readTree(res.body());
            if (!job.equals(r.path("id").asText())) throw new IOException("任务不匹配");
            String state = r.path("state").asText();
            int done = r.path("completed").asInt(), total = r.path("total").asInt();
            if (last != done) {
                store.progress(id, job, done, total);
                last = done;
            }
            if ("failed".equals(state)) {
                store.fail(id, r.path("message").asText("影像推理失败。"));
                return;
            }
            if ("succeeded".equals(state)) {
                if (!mode.equals(r.path("mode").asText("2d")))
                    throw new IOException("分割模型不匹配，请更新推理服务");
                if (total < 1 || total != done) throw new IOException("层数不匹配");
                var mask = model.call(path + "/mask", null);
                if (mask.statusCode() != 200) throw new IOException("未获取到掩码");
                files.persistMask(id, mask.body(), r);
                return;
            }
            Thread.sleep(300);
        }
        store.fail(id, "任务超时，请检查服务后重试。");
    }
}
