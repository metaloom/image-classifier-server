package io.metaloom.classifier.client.model;

import java.util.List;

public class LabelsResponse {

	private int count;
	private List<String> labels;

	public int getCount() {
		return count;
	}

	public void setCount(int count) {
		this.count = count;
	}

	public List<String> getLabels() {
		return labels;
	}

	public void setLabels(List<String> labels) {
		this.labels = labels;
	}
}
