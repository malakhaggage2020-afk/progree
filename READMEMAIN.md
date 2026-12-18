# Progree AI Internship: Tasks

Three AI tasks completed for the Progree internship: NLP text classification, heuristic pathfinding, and a real-time computer-vision pipeline.

| Task | Topic | Folder | Highlights |
|---|---|---|---|
| 2 | Multi-class tweet sentiment classifier | [`task2_nlp_sentiment/`](task2_nlp_sentiment/) | TF-IDF + Logistic Regression on `tweet_eval`; test macro-F1 0.577 |
| 3 | Heuristic pathfinding agent | [`task3_pathfinding/`](task3_pathfinding/) | Dijkstra, A\* (Manhattan, Euclidean) and Q-Learning from scratch; A\* with Manhattan expands ~39% fewer nodes than Dijkstra on 100×100 grids |
| 4 | Real-time object detector and contour segmenter | [`task4_cv_pipeline/`](task4_cv_pipeline/) | YOLOv8 + OpenCV on 4K video; downscaling the classical stage raised the hybrid pipeline from 7.2 to 24.4 FPS |

Each folder contains its own README with the method, results and instructions to run the notebook.

## Task summaries

**Task 2: Sentiment classifier.** Tweets are cleaned, stop-words are removed (negations kept), and words are lemmatized; features are TF-IDF unigrams and bigrams. Three models were compared and the best, Logistic Regression, was tuned with GridSearchCV and evaluated with macro and weighted F1.

**Task 3: Pathfinding.** Dijkstra and A\* share one search engine and differ only in the heuristic. They were benchmarked on random grids (20×20 to 100×100, 10% to 30% obstacles) and generated mazes, logging path length, expanded nodes, runtime and expanded-node density. All algorithms returned optimal paths.

**Task 4: Computer vision.** Gaussian filtering and adaptive thresholding extract shapes by pixel-area bounds, while YOLOv8 detects and tracks objects and a live counter is overlaid on each frame. Four configurations were profiled frame by frame on a Tesla T4; the classical stage was the bottleneck on 4K input. The analysis is in the Task 4 whitepaper.

## Tools
Python, scikit-learn, NLTK, NumPy, pandas, Matplotlib, OpenCV, Ultralytics YOLOv8.
