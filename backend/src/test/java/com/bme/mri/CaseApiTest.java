package com.bme.mri;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.ByteArrayInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.server.ResponseStatusException;
import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.http.HttpStatus.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/** 真实 MVC 路由和文件系统。只替代数据库边界，不需要启动 MySQL。 */
class CaseApiTest {
    private static final String CASE = "a".repeat(32);
    private static final String SCAN = "b".repeat(32);
    private static final byte[] ZIP_HEADER = {'P', 'K', 3, 4};
    @TempDir Path folder;
    private MockMvc api;
    private CaseFiles files;
    private final Records records = new Records();

    private static class Records extends CaseStore {
        String alias, notes, review, stored;
        boolean archived;
        Records() { super(null); }
        @Override public String create(String alias, String notes) {
            this.alias = alias;
            this.notes = notes;
            return CASE;
        }
        @Override public Map<String,Object> detail(String id) {
            return Map.of("id", id, "alias", alias, "notes", notes);
        }
        @Override public void enqueue(String id, String scan, String file, long bytes) {
            if (archived) throw new ResponseStatusException(CONFLICT, "已归档");
            stored = file;
        }
        @Override public void review(String scan, String text) { review = text; }
        @Override public Map<String,Object> report(String scan) {
            return Map.of("scan_id", scan, "review", review, "conclusion", "模型提示");
        }
    }

    @BeforeEach void setup() throws Exception {
        files = new CaseFiles(folder.toString(), records);
        api = MockMvcBuilders.standaloneSetup(new HealthController(),
                new CaseController(records, files, new ScanPreview())).build();
    }

    @Test void integratedUploadCreatesOneCaseAndReturnsDurableScan() throws Exception {
        var submitted = api.perform(multipart("/api/cases/ai").file("files", ZIP_HEADER)
                .param("alias", "  GLI  ")).andExpect(status().isAccepted())
                .andExpect(header().string("Cache-Control", "no-store"))
                .andReturn().getResponse();
        var ticket = new ObjectMapper().readTree(submitted.getContentAsByteArray());
        assertEquals("GLI", records.alias);
        assertEquals(CASE, ticket.get("case_id").asText());
        assertEquals(ticket.get("scan_id").asText() + ".npz", records.stored);
        assertArrayEquals(ZIP_HEADER, Files.readAllBytes(files.read(records.stored)));
    }

    @Test void preservesModeOnStoredInput() throws Exception {
        for (String mode : new String[]{"25d", "compare"}) {
            var submitted = api.perform(multipart("/api/cases/ai").file("files", ZIP_HEADER)
                    .param("mode", mode)).andExpect(status().isAccepted()).andReturn().getResponse();
            var ticket = new ObjectMapper().readTree(submitted.getContentAsByteArray());
            assertEquals(ticket.get("scan_id").asText() + "-" + mode + ".npz", records.stored);
            assertArrayEquals(ZIP_HEADER, Files.readAllBytes(files.read(records.stored)));
        }
    }

    @Test void rejectsUnknownModeBeforeSaving() throws Exception {
        api.perform(multipart("/api/cases/ai").file("files", ZIP_HEADER)
                .param("mode", "unknown")).andExpect(status().isBadRequest());
        assertNull(records.stored);
    }

    @Test void badFileNeverCreatesCase() throws Exception {
        api.perform(multipart("/api/cases/ai").file("files", new byte[]{1}))
                .andExpect(status().isBadRequest());
        assertNull(records.alias);
        assertNull(records.stored);
    }

    @Test void rejectsMixedVisitsBeforeEnqueue() throws Exception {
        var req = multipart("/api/cases/"+CASE+"/brats");
        for (String channel : new String[]{"t1n","t1c","t2w","t2f"}) {
            String visit = channel.equals("t2f") ? "001" : "000";
            req.file(new org.springframework.mock.web.MockMultipartFile("files",
                "BraTS-GLI-00123-"+visit+"-"+channel+".nii", "application/octet-stream", new byte[]{1}));
        }
        api.perform(req).andExpect(status().isBadRequest());
        assertNull(records.stored);
    }

    @Test void healthIsIndependentOfModel() throws Exception {
        String body = api.perform(get("/api/health")).andExpect(status().isOk())
                .andReturn().getResponse().getContentAsString();
        assertEquals("up", new ObjectMapper().readTree(body).path("status").asText());
    }

    @Test void createTrimsAliasAndDoesNotCache() throws Exception {
        api.perform(post("/api/cases").contentType(MediaType.APPLICATION_JSON)
                .content("{\"alias\":\"  Demo  \"}"))
                .andExpect(status().isCreated()).andExpect(header().string("Cache-Control","no-store"));
        assertEquals("Demo", records.alias);
        assertEquals("", records.notes);
    }

    @Test void blankAndLongAliasesFailBeforePersistence() throws Exception {
        for (String alias : new String[]{" ", "a".repeat(65)}) {
            api.perform(post("/api/cases").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"alias\":\"" + alias + "\"}")).andExpect(status().isBadRequest());
        }
        assertNull(records.alias);
    }

    @Test void acceptsAndStoresTheSameBytesUnderARandomName() throws Exception {
        byte[] body = {(byte)0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
        var response = api.perform(post("/api/cases/{id}/scans", CASE)
                .contentType(MediaType.APPLICATION_OCTET_STREAM).content(body))
                .andExpect(status().isAccepted()).andReturn().getResponse();
        var task = new ObjectMapper().readTree(response.getContentAsByteArray());
        assertEquals("QUEUED", task.path("state").asText());
        assertTrue(records.stored.matches("[a-f0-9]{32}[.]npy"));
        assertEquals(task.path("scan_id").asText() + ".npy", records.stored);
        assertArrayEquals(body, Files.readAllBytes(files.read(records.stored)));
    }

    @Test void rejectedAndArchivedUploadsLeaveNoFiles() throws Exception {
        api.perform(post("/api/cases/{id}/scans", CASE)
                .contentType(MediaType.APPLICATION_OCTET_STREAM).content("empty"))
                .andExpect(status().isBadRequest());
        records.archived = true;
        assertThrows(ResponseStatusException.class,
                () -> files.accept(CASE, new ByteArrayInputStream(ZIP_HEADER)));
        try (var paths = Files.list(folder)) { assertEquals(0, paths.count()); }
    }

    @Test void onlyGeneratedNamesInStorageCanBeRead() throws Exception {
        Files.write(folder.resolve("other.npy"), ZIP_HEADER);
        for (String name : new String[]{"other.npy", "../" + CASE + ".npz", CASE + ".npz"}) {
            assertEquals(NOT_FOUND, assertThrows(ResponseStatusException.class,
                    () -> files.read(name)).getStatusCode());
        }
        assertTrue(CaseFiles.zip(ZIP_HEADER));
        assertFalse(CaseFiles.zip(new byte[]{'P','K'}));
    }

    @Test void reviewCannotReplaceTheModelConclusion() throws Exception {
        var result = api.perform(put("/api/reports/{scan}/review", SCAN)
                .contentType(MediaType.APPLICATION_JSON).content("{\"review\":\"  OK  \"}"))
                .andExpect(status().isOk()).andReturn().getResponse();
        assertEquals("OK", records.review);
        assertEquals("模型提示",new ObjectMapper().readTree(result.getContentAsByteArray())
                .path("conclusion").asText());
        api.perform(put("/api/reports/{scan}/review", SCAN)
                .contentType(MediaType.APPLICATION_JSON).content("{\"review\":\""+"x".repeat(1001)+"\"}"))
                .andExpect(status().isBadRequest());
        assertEquals("OK", records.review);
    }
}
