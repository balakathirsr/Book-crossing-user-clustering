# Book-Crossing User Clustering

### Discovering User Groups Using Unsupervised Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Unsupervised-blue)

## Project Overview

This project applies unsupervised machine learning techniques to the Book-Crossing dataset to discover meaningful user groups based on book ratings, reading interactions, and behavioral patterns.

Three clustering algorithms—K-Means, Hierarchical Clustering, and DBSCAN—are implemented and comparatively evaluated to investigate their effectiveness in large-scale user segmentation.

The project demonstrates an end-to-end machine learning workflow, including data preprocessing, feature engineering, hyperparameter experimentation, model evaluation, dimensionality reduction, and result visualization.

## Project Highlights

- 1.14 million book rating records
- 271,379 book records
- 278,859 registered user records
- 105,283 unique users analyzed
- Six-dimensional user feature representation
- Three unsupervised machine learning algorithms
- Seven K-Means configurations
- Seven Hierarchical Clustering configurations
- Six DBSCAN parameter experiments
- Three internal clustering evaluation metrics
- 25 exported data visualizations

## Dataset

The project uses the Book-Crossing dataset, consisting of three primary data files.

| Dataset | Records |
|---|---:|
| Ratings.csv | 1,149,780 |
| Books.csv | 271,379 |
| Users.csv | 278,859 |
| Users included in clustering | 105,283 |

The dataset contains book metadata, user information, and book rating interactions.

## Project Objectives

- Identify meaningful groups of users based on reading behavior.
- Analyze user-book interaction patterns.
- Develop numerical representations of user behavior.
- Compare partition-based, hierarchical, and density-based clustering.
- Investigate the effects of different clustering parameters.
- Evaluate cluster quality and computational efficiency.
- Identify popular books and potential user segmentation opportunities.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Book-Crossing Dataset] --> B[Data Loading]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Feature Preparation]
    E --> F[K-Means Clustering]
    E --> G[Hierarchical Clustering]
    E --> H[DBSCAN Clustering]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Comparative Analysis]
    J --> K[Visualization and Interpretation]
    K --> L[User Segmentation Results]
```

## Technologies Used

| Technology | Application |
|---|---|
| Python | Programming and implementation |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| SciPy | Scientific computing and sparse matrices |
| Scikit-learn | Machine learning algorithms |
| Matplotlib | Data visualization |
| Jupyter Notebook | Interactive development |
| Google Colab | Original experimentation environment |

## Clustering Algorithms

### 1. K-Means Clustering

K-Means partitions users into groups based on similarities in their numerical feature representations.

The project investigates:

- Multiple cluster configurations
- Within-Cluster Sum of Squares (WCSS)
- Elbow method
- Cluster size distribution
- Internal clustering evaluation metrics

#### Elbow Method

![K-Means Elbow Method](visualizations/kmeans_elbow.png)

#### Cluster Distribution

![K-Means Cluster Distribution](visualizations/kmeans_cluster_distribution.png)

### 2. Hierarchical Clustering

Hierarchical Clustering investigates relationships between users through hierarchical grouping.

The analysis includes:

- Multiple cluster configurations
- Cluster distribution analysis
- Within-cluster variation
- Cluster separation and compactness
- Comparison with alternative clustering algorithms

![Hierarchical Cluster Distribution](visualizations/hierarchical_cluster_distribution.png)

### 3. DBSCAN

Density-Based Spatial Clustering of Applications with Noise (DBSCAN) identifies dense user groups while detecting noise and outliers.

The project investigates:

- Epsilon parameter selection
- Minimum samples
- K-distance analysis
- Noise detection
- Cluster distribution
- Execution time
- PCA-based visualization

#### Final DBSCAN Configuration

| Parameter | Value |
|---|---:|
| Epsilon | 0.15 |
| Minimum samples | 10 |
| Total users | 105,283 |
| Identified clusters | 22 |
| Clustered users | 102,818 |
| Noise users | 2,465 |
| Clustered users percentage | 97.66% |
| Noise percentage | 2.34% |

#### K-Distance Analysis

![DBSCAN K-Distance](visualizations/dbscan_k_distance.png)

#### PCA Visualization

![DBSCAN PCA](visualizations/dbscan_pca.png)

#### Final Cluster Distribution

![DBSCAN Cluster Distribution](visualizations/dbscan_final_cluster_distribution.png)

## Model Evaluation

The clustering algorithms were evaluated using three internal validation metrics:

- **Silhouette Score:** Measures cluster cohesion and separation. Higher values are preferred.
- **Davies-Bouldin Index:** Measures cluster similarity and separation. Lower values are preferred.
- **Calinski-Harabasz Index:** Measures the ratio of between-cluster to within-cluster dispersion. Higher values are preferred.

Evaluation was performed using the original six-dimensional feature space rather than the two-dimensional PCA visualization.

### Original Model Population Comparison

| Algorithm | Users Evaluated | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|
| K-Means | 105,283 | 10 | 0.706772 | 0.572687 | 104,764.82 |
| Hierarchical | 105,283 | 10 | 0.954518 | 0.064751 | 6,315.77 |
| DBSCAN | 102,818 | 22 | 0.563699 | 0.478369 | 24,776.69 |

DBSCAN noise points were excluded from internal metric calculations but retained in the original dataset.

Because the evaluated populations differ, these results should not be interpreted as a strictly equivalent comparison.

### Common Population Comparison

To improve comparability, the existing cluster assignments were evaluated using a common population of 102,818 users.

| Algorithm | Clusters Represented | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|
| K-Means | 4 | 0.700081 | 0.504571 | 202,744.31 |
| Hierarchical | 1 | N/A | N/A | N/A |
| DBSCAN | 22 | 0.563699 | 0.478369 | 24,776.69 |

Hierarchical Clustering retained only one cluster in the common population. Its internal evaluation metrics were therefore undefined.

No model retraining or random user sampling was performed for this comparison.

## Key Findings

- K-Means achieved the highest Silhouette Score and Calinski-Harabasz Index among the models with valid common-population metrics.
- DBSCAN achieved the lowest Davies-Bouldin Index in the common-population comparison.
- DBSCAN successfully identified 22 clusters and detected 2,465 noise users.
- Hierarchical Clustering achieved a high original-population Silhouette Score, but its cluster distribution limited meaningful comparison on the common population.
- Model selection depends on cluster balance, noise handling, evaluation scope, computational requirements, and the intended application.

The results demonstrate why multiple evaluation metrics are necessary when comparing unsupervised learning algorithms.

## Additional Visualizations

### Book Popularity Analysis

![Book Popularity](visualizations/book_popularity.png)

### Model Comparison

![Model Comparison](visualizations/model_comparison_01.png)

![Model Comparison](visualizations/model_comparison_02.png)

Additional plots are available in the [visualizations directory](visualizations/).

## Repository Structure

```text
book-crossing-user-clustering/
|
|-- data/
|   |-- Books.csv
|   |-- Ratings.csv
|   |-- Users.csv
|
|-- notebooks/
|   |-- user_clustering.ipynb
|
|-- reports/
|   |-- project_report.pdf
|
|-- results/
|   |-- clustering_results.csv
|   |-- top10_popular_books.txt
|
|-- visualizations/
|   |-- 25 exported PNG visualizations
|
|-- requirements.txt
|-- README.md
```

## Installation and Usage

### 1. Download the repository

Clone the repository using its GitHub URL or download it as a ZIP file.

### 2. Install the required dependencies

Open a terminal in the project root directory and run:

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Obtain the Book-Crossing dataset from an authorized source and place the following files inside the `data` directory:

- Books.csv
- Ratings.csv
- Users.csv

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the project notebook

Navigate to:

```text
notebooks/user_clustering.ipynb
```

Select a Python kernel with the required dependencies installed and execute the notebook cells in order.

**Note:** Large-scale clustering and full-population evaluation may require substantial memory and execution time. The original experiments were conducted in Google Colab. Local execution compatibility is currently being verified.

## Project Deliverables

- [Jupyter Notebook](notebooks/user_clustering.ipynb)
- [Project Report](reports/project_report.pdf)
- [Clustering Results](results/clustering_results.csv)
- [Top 10 Popular Books](results/top10_popular_books.txt)
- [Data Visualizations](visualizations/)

## Potential Applications

- Customer and user segmentation
- Personalized book recommendations
- Reading behavior analysis
- Targeted marketing
- Community discovery
- Outlier detection
- Recommendation system development

## Future Improvements

- Investigate additional clustering algorithms.
- Explore alternative user feature representations.
- Develop cluster-based recommendation models.
- Improve computational scalability.
- Build an interactive dashboard for cluster exploration.
- Evaluate segmentation quality using additional behavioral indicators.

## Academic Background

**University:** Arizona State University (ASU)

**Course:** IFT 511 – Big Data

**Semester:** Fall 2026

**Project:** Discovering User Groups Based on Book Ratings and Reading History

## Project Team

- Balakathir Sellappan Ramalingam
- Abishek Balasubramanian
- Anci Tania Charles Amaldass
- Sai Sagar Galli Ragu

This project was developed collaboratively as part of the graduate-level Big Data coursework at Arizona State University.

## Acknowledgments

- Arizona State University
- IFT 511 – Big Data
- Book-Crossing dataset contributors
- Python and the open-source machine learning community

Dataset ownership and redistribution rights remain subject to the original dataset terms.

---

**Machine Learning | Data Science | Big Data Analytics | User Segmentation | Unsupervised Learning**