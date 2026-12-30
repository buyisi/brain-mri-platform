package com.bme.mri;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.Semaphore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Profile;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 数据库只存相对文件名。客户端不能指定服务器文件名或读取任意路径。 */
@Component
@Profile("cases")
public class CaseFiles {
    private final Path folder;
    private final CaseStore store;
    private final Semaphore slots = new Semaphore(2);

    public CaseFiles(@Value("${mri.storage}") String storage, CaseStore store) throws IOException {
        this.folder = Files.createDirectories(Path.of(storage).toAbsolutePath()).toRealPath();
        this.store = store;
    }

    public record Submission(String case_id, String scan_id, String state) {}

    public String accept(String id, InputStream input) throws IOException {
        return submit(id, "", input).scan_id();
    }

    public Submission submit(String id, String alias, InputStream input) throws IOException {
        return submit(id, alias, input, "2d");
    }

    public Submission submit(String id, String alias, InputStream input, String mode) throws IOException {
        if (!java.util.Set.of("2d", "25d", "compare", "multiclass").contains(mode))
            throw new ResponseStatusException(BAD_REQUEST, "无效的分割模式。");
        if (!slots.tryAcquire()) throw new ResponseStatusException(TOO_MANY_REQUESTS, "提交过多，请稍后重试。");
        try {
            byte[] data = input.readNBytes(ModelGateway.MAX_BYTES + 1);
            if (data.length > ModelGateway.MAX_BYTES)
                throw new ResponseStatusException(PAYLOAD_TOO_LARGE, "文件不能超过 48 MiB。");
            boolean npy = data.length >= 6 && data[0] == (byte)0x93 && data[1] == 'N';
            if (!npy && !zip(data)) throw new ResponseStatusException(BAD_REQUEST, "请提交非空 NPZ 或 NPY 影像。");
            String scan = CaseStore.id();
            // 模式随存档名持久化，重启或重试时从同一记录恢复。旧存档保持原名。
            String file = scan + (mode.equals("2d") ? "" : "-" + mode) + (npy ? ".npy" : ".npz");
            save(file, data);
            try {
                if (id == null) id = store.createWithScan(alias, scan, file, data.length);
                else store.enqueue(id, scan, file, data.length);
            } catch (RuntimeException e) {
                Files.deleteIfExists(folder.resolve(file));
                throw e;
            }
            return new Submission(id, scan, "QUEUED");
        } finally {
            slots.release();
        }
    }

    static boolean zip(byte[] data) {
        return data.length >= 4 && data[0]=='P' && data[1]=='K' && data[2]==3 && data[3]==4;
    }

    public void save(String name, byte[] bytes) throws IOException {
        Path target = folder.resolve(name);
        try (var output = Files.newOutputStream(target, StandardOpenOption.CREATE_NEW)) {
            output.write(bytes);
        }
    }

    public Path read(String name) {
        Path file = folder.resolve(name).normalize();
        if (!name.matches("[0-9a-f]{32}(-(25d|compare|multiclass))?[.]np[yz]") || !folder.equals(file.getParent())
                || Files.isSymbolicLink(file) || !Files.isRegularFile(file))
            throw new ResponseStatusException(NOT_FOUND, "文件缺失，请检查项目数据目录。");
        return file;
    }

    public void persistMask(String scan, byte[] bytes, com.fasterxml.jackson.databind.JsonNode status)
            throws IOException {
        if (!zip(bytes)) throw new IOException("未收到有效 NPZ 掩码。");
        String name = CaseStore.id() + ".npz";
        save(name, bytes);
        try {
            store.finish(scan, name, status);
        } catch (RuntimeException e) {
            Files.deleteIfExists(folder.resolve(name));
            throw e;
        }
    }
}
