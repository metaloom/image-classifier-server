package io.metaloom.classifier.client.model;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonProperty;

public class BatchClassifyResponse {

	private List<ClassifyResponse> results;

	@JsonProperty("total_inference_time_ms")
	private double totalInferenceTimeMs;

	public List<ClassifyResponse> getResults() {
		return results;
	}

	public void setResults(List<ClassifyResponse> results) {
		this.results = results;
	}

	public double getTotalInferenceTimeMs() {
		return totalInferenceTimeMs;
	}

	public void setTotalInferenceTimeMs(double totalInferenceTimeMs) {
		this.totalInferenceTimeMs = totalInferenceTimeMs;
	}
}
