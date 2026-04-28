#!/bin/bash
# =============================================================
# GitHub Repository Setup — Spam Mail Detector
# Run this script ONCE after you've created the GitHub repo
# =============================================================

echo "🚀 Setting up GitHub repository for Spam Mail Detector"
echo "======================================================="

# Step 1: Initialize git
cd spam-mail-detector   # or wherever you cloned/placed the project
git init
git branch -M main

# Step 2: Add all files
git add .
git status

# Step 3: First commit
git commit -m "🎉 Initial commit: Spam Mail Detector

- Text preprocessing pipeline (lowercase, URL/phone/currency normalization, stopword removal)
- TF-IDF + Bag-of-Words feature extraction with n-gram support
- 15 handcrafted NLP meta-features
- Multi-model training: Naive Bayes, Logistic Regression, Linear SVM, Random Forest
- Full evaluation: accuracy, precision, recall, F1, ROC-AUC, cross-validation
- Auto-generated reports and visualizations
- SpamDetector inference API
- Unit + integration test suite
- GitHub Actions CI pipeline"

# Step 4: Connect to GitHub (replace with YOUR repo URL)
# Create the repo first at: https://github.com/new
git remote add origin https://github.com/YOUR_USERNAME/spam-mail-detector.git

# Step 5: Push
git push -u origin main

echo ""
echo "✅ Done! Your repository is live at:"
echo "   https://github.com/YOUR_USERNAME/spam-mail-detector"
echo ""
echo "📌 Next steps:"
echo "   1. Add a description on GitHub: 'SMS/Email spam classifier using TF-IDF + ML'"
echo "   2. Add topics: machine-learning, nlp, spam-detection, scikit-learn, python"
echo "   3. Enable GitHub Actions in the Actions tab"
echo "   4. Add a project screenshot to the README"
