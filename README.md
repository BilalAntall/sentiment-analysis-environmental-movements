# Sentiment Analysis of Environmental Conservation Movements

**A research-driven data analysis and machine learning project that studies how audiences react to environmental conservation content across YouTube.**

This project analyzes public comments from climate and environmental conservation videos, labels sentiment patterns, visualizes engagement behavior, and benchmarks multiple machine learning models for sentiment classification. The work combines data scraping, natural language preprocessing, exploratory visualization, classical ML, boosting models, deep learning, and BERT experimentation.

![Model accuracy comparison](assets/figures/model-accuracy-comparison.png)

## Why This Project Matters

Environmental conservation movements live or die through public perception. Videos about climate change, Greenpeace, environmental activism, and sustainability often trigger very different reactions: support, skepticism, fatigue, denial, curiosity, and political disagreement.

This project turns that messy comment-space into measurable signals:

- Which conservation videos attract the most discussion?
- How does sentiment vary across channels and movements?
- Can machine learning classify audience sentiment from noisy YouTube comments?
- Which model family performs best on environmental-discourse text?
- How do classical NLP models compare with boosted trees, LSTM, and BERT-style approaches?

## Dataset

The dataset contains YouTube comments collected from environmental conservation and climate-related videos, including Greenpeace, National Geographic, Kurzgesagt, and debate-oriented environmental content.

![Dataset comment distribution](assets/figures/dataset-comment-distribution.png)

The combined dataset contains **3,982 comments** with video metadata such as:

- Video title
- Channel
- Subscriber count
- View count
- Upload date
- Likes
- Comment text

![Video comment coverage](assets/figures/video-comment-coverage.png)

## Research Workflow

The project follows a full data analysis and modeling pipeline:

1. **Data collection** from public YouTube video pages using Selenium.
2. **Text preprocessing** with tokenization, stopword removal, lemmatization, and comment cleaning.
3. **Sentiment scoring** using VADER to create polarity labels.
4. **Exploratory data visualization** across channels, views, likes, polarity, and upload timelines.
5. **Feature engineering** with CountVectorizer and TF-IDF.
6. **Model benchmarking** across classical, ensemble, boosting, neural, and transformer-based approaches.
7. **Research reporting** through executed notebooks and a final paper.

## Models Explored

The project benchmarks a wide range of sentiment classifiers:

| Model | Role in the Study |
| --- | --- |
| VADER | Rule-based sentiment polarity labeling |
| SVM | TF-IDF baseline for margin-based classification |
| Multinomial Naive Bayes | Lightweight text classification baseline |
| Logistic Regression | Strong linear baseline for sparse text features |
| KNN | Distance-based baseline |
| Random Forest | Ensemble tree model |
| XGBoost | Boosted-tree model for structured text features |
| LightGBM | Gradient boosting model optimized for speed |
| CatBoost | Boosting model with strong generalization behavior |
| RNN-LSTM | Deep learning sequence model |
| BERT | Transformer-based experimentation path |

## Results Snapshot

The strongest parsed result from the executed notebook was **CatBoost on the expanded dataset**, reaching approximately **74.8% accuracy**. XGBoost, Logistic Regression, LightGBM, and Random Forest also performed competitively on the expanded dataset.

| Model | Focused Set | Expanded Set |
| --- | ---: | ---: |
| CatBoost | 65.8% | **74.8%** |
| XGBoost | 70.9% | 73.8% |
| Logistic Regression | 56.3% | 73.6% |
| LightGBM | 58.3% | 73.3% |
| Random Forest | 67.3% | 73.1% |
| SVM | 54.8% | 69.7% |
| Naive Bayes | 56.8% | 63.2% |
| KNN | 26.1% | 31.3% |

## Model Diagnostics

The notebook includes confusion matrices and training curves to show where each model succeeds or struggles.

### Random Forest and XGBoost

![Random Forest and XGBoost confusion matrices](assets/notebook-outputs/cell-081-rfc-final-df2-02.png)

### Logistic Regression

![Logistic regression diagnostics](assets/notebook-outputs/cell-071-lr-final-df2-01.png)

### LightGBM

![LightGBM confusion matrix](assets/notebook-outputs/cell-086-lightgbm-final-df2-01.png)

### CatBoost

![CatBoost confusion matrix](assets/notebook-outputs/cell-092-catboost-final-df2-01.png)

### RNN-LSTM

![RNN-LSTM training curves](assets/notebook-outputs/cell-097-rnn-lstm-final-df2-01.png)

## Repository Structure

```text
sentiment-analysis-environmental-movements/
├── assets/
│   ├── figures/
│   │   ├── dataset-comment-distribution.png
│   │   ├── model-accuracy-comparison.png
│   │   ├── model_accuracy_results.csv
│   │   └── video-comment-coverage.png
│   └── notebook-outputs/
│       └── extracted model charts and confusion matrices
├── data/
│   ├── environmental_comments_combined.csv
│   └── source-specific comment datasets
├── notebooks/
│   ├── sentiment_modeling_and_visualization.ipynb
│   └── youtube_data_collection.ipynb
├── reports/
│   └── sentiment-analysis-environmental-conservation-movements.pdf
├── requirements.txt
└── README.md
```

## Notebooks

- [`notebooks/sentiment_modeling_and_visualization.ipynb`](notebooks/sentiment_modeling_and_visualization.ipynb) contains the main analysis, visualization, preprocessing, model training, and evaluation workflow.
- [`notebooks/youtube_data_collection.ipynb`](notebooks/youtube_data_collection.ipynb) contains the Selenium-based collection process used for public YouTube metadata and comments.

The BERT section was designed around a Colab checkpoint workflow, so users who want to reproduce that section should provide their own local or cloud BERT checkpoint path.

## Research Paper

The full project write-up is included here:

[`reports/sentiment-analysis-environmental-conservation-movements.pdf`](reports/sentiment-analysis-environmental-conservation-movements.pdf)

## Tech Stack

- **Python** for data analysis and modeling
- **Pandas / NumPy** for dataset handling
- **NLTK / VADER** for preprocessing and sentiment polarity
- **Scikit-learn** for classical ML pipelines
- **XGBoost, LightGBM, CatBoost** for boosted classification models
- **TensorFlow / Keras** for RNN-LSTM experimentation
- **PyTorch / Transformers** for BERT experimentation
- **Plotly, Matplotlib, Seaborn** for visual analytics
- **Selenium** for YouTube data collection
- **Jupyter Notebook** for iterative research and reporting

## Running the Project

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open the main notebook:

```bash
jupyter notebook notebooks/sentiment_modeling_and_visualization.ipynb
```

The notebooks include executed outputs, so the project can be reviewed without retraining every model.

## Status

This was built as a Data Analysis and Visualization research project. It is not hosted as a web app; the value is in the research pipeline, visual analysis, model comparison, and final paper.
