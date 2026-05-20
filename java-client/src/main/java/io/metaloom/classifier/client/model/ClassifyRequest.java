package io.metaloom.classifier.client.model;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

@JsonInclude(JsonInclude.Include.NON_NULL)
public class ClassifyRequest {

	@JsonProperty("image")
	private final String image;

	@JsonProperty("top_k")
	private final Integer topK;

	public ClassifyRequest(String image, Integer topK) {
		this.image = image;
		this.topK = topK;
	}

	public String getImage() {
		return image;
	}

	public Integer getTopK() {
		return topK;
	}
}
