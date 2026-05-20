package io.metaloom.classifier.client;

public abstract class AbstractClientTest {

	private static final String BASE_URL = "http://localhost:8333";

	public ImageClassifierClient client() {
		return ImageClassifierClient.newBuilder()
			.setBaseURL(BASE_URL)
			.build();
	}
}
