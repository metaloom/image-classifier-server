package io.metaloom.classifier.client;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Path;
import java.util.List;

import io.metaloom.classifier.client.impl.ImageClassifierClientBuilderImpl;
import io.metaloom.classifier.client.model.BatchClassifyResponse;
import io.metaloom.classifier.client.model.ClassifyResponse;
import io.metaloom.classifier.client.model.HealthResponse;
import io.metaloom.classifier.client.model.LabelsResponse;

public interface ImageClassifierClient {

	public static final String DEFAULT_BASEURL = "http://localhost:8000";

	public static ImageClassifierClient newClient() {
		return newBuilder().setBaseURL(DEFAULT_BASEURL).build();
	}

	public static Builder newBuilder() {
		return new ImageClassifierClientBuilderImpl();
	}

	public interface Builder {
		ImageClassifierClient build();

		String baseURL();

		Builder setBaseURL(String baseURL);
	}

	/**
	 * Classify a single image provided as a base64-encoded string.
	 */
	ClassifyResponse classifyByBase64(String base64Image) throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Classify a single image provided as a base64-encoded string, returning the given number of top labels.
	 */
	ClassifyResponse classifyByBase64(String base64Image, int topK) throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Classify a single image from a file path.
	 */
	ClassifyResponse classifyByFile(Path imagePath) throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Classify multiple images provided as base64-encoded strings.
	 */
	BatchClassifyResponse classifyBatchByBase64(List<String> base64Images) throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Classify multiple images provided as base64-encoded strings, returning the given number of top labels per image.
	 */
	BatchClassifyResponse classifyBatchByBase64(List<String> base64Images, int topK)
		throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Return server health status.
	 */
	HealthResponse health() throws URISyntaxException, IOException, InterruptedException;

	/**
	 * Return the list of candidate labels loaded by the server.
	 */
	LabelsResponse labels() throws URISyntaxException, IOException, InterruptedException;
}
