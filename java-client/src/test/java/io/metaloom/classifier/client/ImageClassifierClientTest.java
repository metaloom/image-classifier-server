package io.metaloom.classifier.client;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;

import io.metaloom.classifier.client.model.BatchClassifyResponse;
import io.metaloom.classifier.client.model.ClassifyResponse;
import io.metaloom.classifier.client.model.HealthResponse;
import io.metaloom.classifier.client.model.LabelScore;
import io.metaloom.classifier.client.model.LabelsResponse;

public class ImageClassifierClientTest extends AbstractClientTest {

	private static final String TEST_IMAGE_PATH = "src/test/resources/images/test.jpg";

	@Test
	public void testHealth() throws URISyntaxException, IOException, InterruptedException {
		HealthResponse response = client().health();
		assertThat(response.getStatus()).isEqualTo("ready");
		assertThat(response.getModel()).isNotBlank();
	}

	@Test
	public void testLabels() throws URISyntaxException, IOException, InterruptedException {
		LabelsResponse response = client().labels();
		assertThat(response.getCount()).isGreaterThan(0);
		assertThat(response.getLabels()).hasSize(response.getCount());
	}

	@Test
	public void testClassifyByFile() throws URISyntaxException, IOException, InterruptedException {
		ClassifyResponse response = client().classifyByFile(Path.of(TEST_IMAGE_PATH));
		assertClassifyResponse(response);
	}

	@Test
	public void testClassifyByBase64() throws URISyntaxException, IOException, InterruptedException {
		byte[] bytes = java.nio.file.Files.readAllBytes(Path.of(TEST_IMAGE_PATH));
		String base64 = java.util.Base64.getEncoder().encodeToString(bytes);
		ClassifyResponse response = client().classifyByBase64(base64);
		assertClassifyResponse(response);
	}

	@Test
	public void testClassifyByBase64WithTopK() throws URISyntaxException, IOException, InterruptedException {
		byte[] bytes = java.nio.file.Files.readAllBytes(Path.of(TEST_IMAGE_PATH));
		String base64 = java.util.Base64.getEncoder().encodeToString(bytes);
		ClassifyResponse response = client().classifyByBase64(base64, 3);
		assertThat(response.getLabels()).hasSize(3);
	}

	@Test
	public void testClassifyBatchByBase64() throws URISyntaxException, IOException, InterruptedException {
		byte[] bytes = java.nio.file.Files.readAllBytes(Path.of(TEST_IMAGE_PATH));
		String base64 = java.util.Base64.getEncoder().encodeToString(bytes);
		BatchClassifyResponse response = client().classifyBatchByBase64(List.of(base64, base64));
		assertThat(response.getResults()).hasSize(2);
		assertThat(response.getTotalInferenceTimeMs()).isGreaterThan(0);
		for (ClassifyResponse result : response.getResults()) {
			assertClassifyResponse(result);
		}
	}

	private void assertClassifyResponse(ClassifyResponse response) {
		assertThat(response.getLabels()).isNotEmpty();
		assertThat(response.getInferenceTimeMs()).isGreaterThan(0);
		LabelScore top = response.getLabels().get(0);
		assertThat(top.getLabel()).isNotBlank();
		assertThat(top.getScore()).isBetween(-1.0f, 1.0f);
	}
}
