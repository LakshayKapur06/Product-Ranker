# Adaptive Product Ranking

Streamlit demonstration of two fitted LambdaMART rankers on the same Amazon Science ESCI candidates. Select a query and press **Compare rankings**. The demo shows the top three products from each model, the human relevance judgments and how far each product moved. Expand **Inspect all candidates** to check the complete ranking.

For a live walkthrough, start with **small utility trailer for car**, then choose **noodle and boo hair spray** to show a case where the hybrid scores lower. Both sets of trained trees run on demand. The lexical inputs and the MiniLM title similarity were computed offline for the four benchmark queries.

## Run locally

Use Python 3.13.

```shell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For Streamlit Community Cloud use `streamlit_app.py` as the entry point and choose Python 3.13. Streamlit installs the Python requirements and the Linux OpenMP dependency during deployment.

## Evaluation and data

The two arms used 5,000 training queries, 375 validation queries, and the same 2,000 held-out US ESCI queries. The matched lexical model scored 0.6996 NDCG@10, and the hybrid scored 0.7149. The paired 95% interval for the difference was +0.0091 to +0.0214. First-result complement or irrelevant errors fell from 15.45% to 12.90%. These are offline benchmark results.

The four examples contain selected query and product text from [Amazon Science ESCI](https://github.com/amazon-science/esci-data), redistributed with its license and notice. Feature vectors are derived from those selected rows. [ESCI benchmark paper](https://arxiv.org/abs/2206.06588)
