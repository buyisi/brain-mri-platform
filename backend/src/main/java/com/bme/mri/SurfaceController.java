package com.bme.mri;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.StandardCopyOption;
import org.springframework.context.annotation.Profile;
import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import static org.springframework.http.HttpStatus.*;

/** 只在请求 3D 时重建。检查和报告的完成状态完全独立于这条路径。 */
@RestController
@Profile("cases")
public class SurfaceController {
    private final CaseStore store;
    private final CaseFiles files;
    private final ModelGateway model;
    private static final int LIMIT = 20_000_000;
    private static final String FAILURE = "3D 生成失败，请查看 2D 结果";

    public SurfaceController(CaseStore store, CaseFiles files, ModelGateway model) {
        this.store = store;
        this.files = files;
        this.model = model;
    }

    @GetMapping("/api/cases/{id}/scans/{scan}/surface")
    public ResponseEntity<byte[]> surface(@PathVariable String id, @PathVariable String scan,
                                         @RequestParam(defaultValue="primary") String variant) {
        if (!java.util.Set.of("primary", "2d", "difference").contains(variant))
            throw new ResponseStatusException(BAD_REQUEST, "未知的三维视图");
        try {
            return ResponseEntity.ok().cacheControl(CacheControl.noStore())
                    .contentType(MediaType.parseMediaType("model/gltf-binary"))
                    .body(render(id, scan, variant));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ResponseStatusException(SERVICE_UNAVAILABLE, FAILURE);
        } catch (IOException e) {
            throw new ResponseStatusException(BAD_GATEWAY, FAILURE);
        }
    }

    // 同时只有一个建模进程。缓存跟随不可变的输入文件和预测文件，先校验归属再读缓存。
    private synchronized byte[] render(String id, String scan, String variant) throws IOException, InterruptedException {
        if (!id.matches("[a-f0-9]{32}") || !scan.matches("[a-f0-9]{32}"))
            throw new ResponseStatusException(NOT_FOUND, FAILURE);
        var mask = files.read(store.file(id, scan, true));
        var image = files.read(store.file(id, scan, false));
        var target = image.resolveSibling(scan + "-" + mask.getFileName().toString().substring(0, 32) + "-v2-" + variant + ".glb");
        if (Files.isRegularFile(target, LinkOption.NOFOLLOW_LINKS) && Files.size(target) <= LIMIT) {
            byte[] cached = Files.readAllBytes(target);
            if (valid(cached)) return cached;
        }
        if (Files.size(image) > ModelGateway.MAX_BYTES || Files.size(mask) > 12L*1024*1024)
            throw new ResponseStatusException(PAYLOAD_TOO_LARGE, FAILURE);
        byte[] source = Files.readAllBytes(image);
        byte[] prediction = Files.readAllBytes(mask);
        byte[] packet = ByteBuffer.allocate(4 + source.length + prediction.length).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(source.length).put(source).put(prediction).array();
        var response = model.call("/surface/" + id + "/" + scan + "?variant=" + variant, packet);
        byte[] data = response.body();
        if (response.statusCode() != 200 || !valid(data))
            throw new ResponseStatusException(UNPROCESSABLE_ENTITY, FAILURE);
        var tmp = Files.createTempFile(image.getParent(), "surface-", ".part");
        try {
            Files.write(tmp, data);
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } finally {
            Files.deleteIfExists(tmp);
        }
        return data;
    }

    private static boolean valid(byte[] data) {
        if (data.length < 28 || data.length > LIMIT) return false;
        var header = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        return header.getInt() == 0x46546c67 && header.getInt() == 2 && header.getInt() == data.length;
    }
}
