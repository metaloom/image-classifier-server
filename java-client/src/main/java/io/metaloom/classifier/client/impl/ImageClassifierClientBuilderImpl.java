package io.metaloom.classifier.client.impl;

import java.util.Objects;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import io.metaloom.classifier.client.ImageClassifierClient;

public class ImageClassifierClientBuilderImpl implements ImageClassifierClient.Builder {

	private static final Logger logger = LoggerFactory.getLogger(ImageClassifierClientBuilderImpl.class);
	private String baseURL;

	@Override
	public ImageClassifierClient build() {
		Objects.requireNonNull(baseURL, "You must specify the baseURL for the client.");
		return new ImageClassifierClientImpl(this);
	}

	@Override
	public String baseURL() {
		return baseURL;
	}

	@Override
	public ImageClassifierClient.Builder setBaseURL(String baseURL) {
		if (baseURL != null && !baseURL.endsWith("/")) {
			baseURL += "/";
		}
		this.baseURL = baseURL;
		return this;
	}
}
