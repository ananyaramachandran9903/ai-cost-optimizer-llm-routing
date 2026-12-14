# AI Cost Optimizer: When Is a Cheaper LLM Good Enough?

## Project Overview

Premium AI models cost several times more than cheaper ones, but in our data the cheaper model's answer was preferred as much as or more than the premium one about half the time.

The question is which half.

For this project, our team built a router that decides, request by request, whether to send a prompt to the cheaper model or the premium one. We trained it on 57,477 real head-to-head votes from LMArena, where people compare two AI answers to the same prompt and pick the better one.

We then went further and built a deep-learning router to see how much better prediction could improve savings.

---

## Business Objective

Reduce AI model spend without a noticeable drop in answer quality.

### Key Business Questions

1. Can we save money by using the cheaper model when it is likely to be good enough?
2. How much does adding price information to the routing decision help?
3. Does a model's history of head-to-head votes beat an off-the-shelf AI judge?
4. Can a deep-learning router that reads the prompt save even more?

---

## Dataset

Source: LMArena Human Preference Dataset (Hugging Face, `lmarena-ai/arena-human-preference-55k`)

Dataset scope:

* 57,477 head-to-head comparisons
* 64 AI models
* 31% of votes were ties
* 87 model pairs with at least 100 comparisons, prices for both models, and a cost gap of at least 2x (18,035 comparisons)

Data was split into training (12,537 comparisons), validation (2,761), and test (2,737). Repeated prompts were kept in the same split.

The cheaper model counts as "good enough" if it wins or ties.

---

## Tools Used

* Python
* Pandas
* Scikit-learn
* PyTorch
* Sentence Transformers (Qwen3 embeddings)
* Hugging Face Datasets
* Matplotlib
* Google Colab

---

## Methodology

### 1. Data Cleaning and Exploration

Cleaned the votes, built a train / validation / test split grouped by prompt, and checked for position bias and whether longer answers tend to win.

### 2. Cost Estimation

Estimated the cost of each request from model list prices and token counts.

### 3. Feature Engineering

Built prompt features (length, code, math, language), model features, and each pair's win-or-tie history using training data only.

### 4. Classifiers

Trained logistic regression, a decision tree, a random forest, and Naive Bayes to predict whether the cheaper model would win or tie. We also compared against an off-the-shelf AI judge (Jev).

### 5. Routing Simulation

Tested routing rules that switch to the cheaper model based on quality alone, price alone, or both. Every cutoff was chosen on the validation set with a 10% target for worse answers, then applied unchanged to the test set.

### 6. Deep-Learning Router

* Measured how consistent human votes are, to see how predictable they are at all
* Turned each prompt into a vector using the Qwen3 embedding model
* Built a neural router based on RouteLLM that also learns to predict each model's refusals and answer length
* Combined the router with pair history and the AI judge
* Grouped prompts into 16 topics to see where cheaper models hold up

---

## Key Findings

### Finding 1: Price-Aware Routing Saves About a Third of the Cost

The recommended rule combines each model pair's win-or-tie history with the price gap. On the test set:

* Cost per 1,000 requests fell from $9.90 to $6.48, a 34.5% saving
* 11.0% of answers were worse, close to the 10% target

### Finding 2: Adding Price Doubles the Savings

Routing on quality alone saved 15.9%. Adding the price gap raised savings to 33.3%, because switching saves almost nothing when two models cost about the same.

### Finding 3: Vote History Beat an Off-the-Shelf AI Judge

At about the same rate of worse answers, vote history saved 34.5%, compared with 20.3% for the AI judge and 19.5% for random switching.

### Finding 4: A Few Model Pairs Drive Most of the Savings

5 of the 87 model pairs accounted for about 49% of the savings.

### Finding 5: Human Votes Are Predictable, but Not From the Prompt Alone

When the same prompt went to the same two models more than once, people voted the same way 80.3% of the time. The neural router beat the random forest on validation (AUC 0.644 vs 0.613), and combined with pair history it gave the best prediction in the project. But it still captured only about a sixth of the predictable signal, because most of the outcome depends on the answers themselves, which a router cannot see before choosing.

### Finding 6: Better Prediction Did Not Mean More Savings

Adding the neural router did not increase savings (33.1% compared with 34.5% for pair history alone). The money sits in a few expensive model pairs, and simple pair-level knowledge already captures it.

---

## Business Recommendations

1. Start with a simple, price-aware rule based on each model pair's history.
2. Focus on the few model pairs where switching saves the most.
3. Only invest in a prompt-reading router if it can use more than the prompt, such as a first draft from the cheaper model.

---

## Limitations

Costs are simulated from list prices and estimated token counts. The results cover 87 model pairs from 2023, and new models have no vote history. Counting ties as failures raises the worse-answer rate from 11.0% to 16.9% at the same savings.

---

## Project Structure

```text
ai-cost-optimizer-llm-routing/
│
├── README.md
│
├── notebooks/
│   ├── 01_tasks1-4_data_costs_features_classifiers.ipynb
│   ├── 02_task5_routing_simulation.ipynb
│   └── 03_task6_neural_router.ipynb
│
└── presentation/
    └── ai_cost_optimizer_deck.mp4
```

---

## Running the Project

The notebooks were built in Google Colab and run in order, sharing a `data/` folder on Google Drive. Each later notebook only reads saved files, so it can run in a fresh session. Task 6 needs a GPU the first time to create the Qwen3 embeddings. The optional AI judge scores need an OpenRouter API key saved as a Colab secret named `OPENROUTER_API_KEY`.

---

## Future Improvements

* Run a small live pilot to measure actual spend
* Collect fresh votes for the model pairs we would deploy
* Test a cascade, where the cheaper model answers first and hands off to the premium model when needed

---

## Authors

Group project completed for **Advanced Machine Learning & Deep Learning**, MS Business Analytics & AI, McCombs School of Business.

* Erik Schmitz
* Ananya Ramachandran
* Elizabeth Basta
* Sahithi Paliviri
* Bhavya Vatsavayi

**My contribution:** I built the feature engineering (Task 3) and the deep-learning router (Task 6), including the vote consistency analysis, the Qwen3 prompt embeddings, the neural router, and the combined routing analysis.
