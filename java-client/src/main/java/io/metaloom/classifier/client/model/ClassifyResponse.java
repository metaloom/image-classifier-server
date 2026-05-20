package io.metaloom.classifier.client.model;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonProperty;

public class ClassifyResponse {

	private List<LabelScore> labels;

	@JsonProperty("inference_time_ms")
	private double inferenceTimeMs;

	public List<LabelScore> getLabels() {
		return labels;
	}

	public void setLabels(List<LabelScore> labels) {
		this.labels = labels;
	}

	public double getInferenceTimeMs() {
		return inferenceTimeMs;
	}

	public void setInferenceTimeMs(double inferenceTimeMs) {
		this.inferenceTimeMs = inferenceTimeMs;
	}
}
