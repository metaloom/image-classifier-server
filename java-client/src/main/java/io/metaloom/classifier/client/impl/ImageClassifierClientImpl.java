package io.metaloom.classifier.client.impl;

import java.io.IOException;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpRequest.BodyPublishers;
import java.net.http.HttpResponse;
import java.net.http.HttpResponse.BodyHandlers;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Base64;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.fasterxml.jackson.databind.ObjectMapper;

import io.metaloom.classifier.client.ImageClassifierClient;
import io.metaloom.classifier.client.model.BatchClassifyRequest;
import io.metaloom.classifier.client.model.BatchClassifyResponse;
import io.metaloom.classifier.client.model.ClassifyRequest;
import io.metaloom.classifier.client.model.ClassifyResponse;
import io.metaloom.classifier.client.model.HealthResponse;
import io.metaloom.classifier.client.model.LabelsResponse;

public class ImageClassifierClientImpl implements ImageClassifierClient {

	private static final Logger logger = LoggerFactory.getLogger(ImageClassifierClientImpl.class);
	private final String baseURL;
	private final ObjectMapper mapper = new ObjectMapper();

	protected ImageClassifierClientImpl(ImageClassifierClient.Builder builder) {
		this.baseURL = builder.baseURL();
	}

	@Override
	public ClassifyResponse classifyByBase64(String base64Image) throws URISyntaxException, IOException, InterruptedException {
		return classifyByBase64(base64Image, null);
	}

	@Override
	public ClassifyResponse classifyByBase64(String base64Image, int topK)
		throws URISyntaxException, IOException, InterruptedException {
		return classifyByBase64(base64Image, Integer.valueOf(topK));
	}

	private ClassifyResponse classifyByBase64(String base64Image, Integer topK)
		throws URISyntaxException, IOException, InterruptedException {
		ClassifyRequest request = new ClassifyRequest(base64Image, topK);
		String json = invokePost(request, "classify/base64");
		return mapper.readValue(json, ClassifyResponse.class);
	}

	@Override
	public ClassifyResponse classifyByFile(Path imagePath) throws URISyntaxException, IOException, InterruptedException {
		byte[] bytes = Files.readAllBytes(imagePath);
		String base64 = Base64.getEncoder().encodeToString(bytes);
		return classifyByBase64(base64);
	}

	@Override
	public BatchClassifyResponse classifyBatchByBase64(List<String> base64Images)
		throws URISyntaxException, IOException, InterruptedException {
		return classifyBatchByBase64(base64Images, null);
	}

	@Override
	public BatchClassifyResponse classifyBatchByBase64(List<String> base64Images, int topK)
		throws URISyntaxException, IOException, InterruptedException {
		return classifyBatchByBase64(base64Images, Integer.valueOf(topK));
	}

	private BatchClassifyResponse classifyBatchByBase64(List<String> base64Images, Integer topK)
		throws URISyntaxException, IOException, InterruptedException {
		BatchClassifyRequest request = new BatchClassifyRequest(base64Images, topK);
		String json = invokePost(request, "classify/batch/base64");
		return mapper.readValue(json, BatchClassifyResponse.class);
	}

	@Override
	public HealthResponse health() throws URISyntaxException, IOException, InterruptedException {
		String json = invokeGet("health");
		return mapper.readValue(json, HealthResponse.class);
	}

	@Override
	public LabelsResponse labels() throws URISyntaxException, IOException, InterruptedException {
		String json = invokeGet("labels");
		return mapper.readValue(json, LabelsResponse.class);
	}

	private String invokeGet(String path) throws URISyntaxException, IOException, InterruptedException {
		String fullURL = baseURL + path;
		HttpRequest request = HttpRequest.newBuilder()
			.uri(new URI(fullURL))
			.header("Accept", "application/json")
			.GET()
			.build();
		HttpResponse<String> response = HttpClient.newBuilder()
			.version(HttpClient.Version.HTTP_1_1)
			.connectTimeout(Duration.ofMinutes(5))
			.build()
			.send(request, BodyHandlers.ofString());
		int code = response.statusCode();
		if (code < 200 || code > 299) {
			throw new IOException("Failed to handle request. Got code " + code + " from server.");
		}
		return response.body();
	}

	private <T> String invokePost(T requestModel, String path) throws URISyntaxException, IOException, InterruptedException {
		String fullURL = baseURL + path;
		String json = mapper.writeValueAsString(requestModel);
		HttpRequest request = HttpRequest.newBuilder()
			.uri(new URI(fullURL))
			.header("Content-Type", "application/json")
			.header("Accept", "application/json")
			.POST(BodyPublishers.ofString(json))
			.build();
		HttpResponse<String> response = HttpClient.newBuilder()
			.version(HttpClient.Version.HTTP_1_1)
			.connectTimeout(Duration.ofMinutes(5))
			.build()
			.send(request, BodyHandlers.ofString());
		int code = response.statusCode();
		if (code < 200 || code > 299) {
			logger.error("Failed to process request. Got response {}", response.body());
			throw new IOException("Failed to handle request. Got code " + code + " from server.");
		}
		return response.body();
	}
}
