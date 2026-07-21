import kagglehub

# Download latest version
path = kagglehub.dataset_download("hadikp/resume-data-pdf")

print("Path to dataset files:", path)
