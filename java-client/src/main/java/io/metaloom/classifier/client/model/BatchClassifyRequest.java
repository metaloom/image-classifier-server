package io.metaloom.classifier.client.model;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

@JsonInclude(JsonInclude.Include.NON_NULL)
public class BatchClassifyRequest {

	@JsonProperty("images")
	private final List<String> images;

	@JsonProperty("top_k")
	private final Integer topK;

	public BatchClassifyRequest(List<String> images, Integer topK) {
		this.images = images;
		this.topK = topK;
	}

	public List<String> getImages() {
		return images;
	}

	public Integer getTopK() {
		return topK;
	}
}
