# MEG-Classifier

Decoding which image a person saw or imagined from MEG recordings (Kaggle IMAGINE-decoding challenge). Python, MNE, scikit-learn.

**Competition:** https://www.kaggle.com/competitions/the-imagine-decoding-challenge

## Summary
| Setup | Test accuracy | Test F1 |
|---|---|---|
| Pooled across subjects | 0.166 | 0.166 |
| Per-subject (average) | 0.162 | 0.151 |

Chance is about 0.10. Both setups beat chance, but only modestly, so this is a baseline.

**Pipeline:** load with MNE → notch (60 Hz) and 1–40 Hz band-pass → baseline correction → crop to 0–1 s after onset → time-domain and short-time-Fourier band-power features → scaling + PCA (75% variance) → SVC with stratified k-fold.

## Roadmap (next version)
This repo is a first pass built for a course project. I plan to revisit it with current MEG/EEG decoding methods and compare each against this baseline using the same splits, including leave-one-subject-out:
- [ ] Riemannian-geometry features (covariance matrices with tangent-space projection) feeding a linear classifier
- [ ] Compact convolutional networks for M/EEG (e.g. EEGNet-style models)
- [ ] Use the full imagine window (up to 5 s) instead of cropping to 1 s
- [ ] Review recent literature on image decoding from MEG (including contrastive / pretrained-embedding approaches) and apply what is feasible with this dataset size
- [ ] Report confidence intervals across folds and subjects

---
The original write-up follows below.

This is an open source classifier model I created using MEG data from the IMAGINE-decoding challenge competition on Kaggle. The main goal is to build a machine learning classifier model that predicts the image a subject is thinking about from MEG data. Link: https://www.kaggle.com/competitions/the-imagine-decoding-challenge.

For my final project, I set out to determine if it was possible to train a decoder to classify images that people imagined using Magnetoencephalography, or MEG, data from both when participants were shown the images, called the localizer trials, and when they were told to close their eyes and imagine the image, called the imagine trials. This problem interested me because of its applications in Brain-computer interfaces, and I have also done some machine learning projects as part of clubs before, but have never used MEG or brain scan data before. 

Essentially, my project takes in MEG data, loads and performs preprocessing on it, generates features in the time and time-frequency domains using short-time Fourier transforms, performs EDA on the data, showcasing subject to subject variability and a feature to class correlation matrix, splits the data into an individual or pooled dataset, performs scaling and PCA on the data, trains a support vector classification model on the data using stratified folds, then reports summary statistics and a confusion matrix. I met the computation requirements through computing features and running my machine learning model. I met the statistics requirements through computing correlations in the EDA phase and summary statistics for the model. I met the visualization requirements through visualizing the preprocessing step, correlation matrix, subject to subject variability, and the confusion matrix. 

First the loader function loads in MEG data from a subject’s data path using the MNE package for the other functions to access it, then labels each one with the subject name, data for the localizer and imagine trials in an array, labels for the trials, trial names, sampling frequency, and range of times for both trials, returning this as a dictionary.

Next the preprocess function replaces nans in the data with zeroes, applies a notch filter to filter out background interference using a 60 Hz filter because power grids operate at that frequency, applies a band pass filter to filter only signals within 1-40 Hz, then performed a baseline correction in order to potentially reduce drift, then cropped the localizer and imagine data from 0 to 1 seconds after stimulus onset. This step is helpful to reduce the noise of the signal so the model can learn better

The timeDomainFeatures function flattens time domain data, which is originally in the shape (n_trials, n_channels, n_timepoints) to 2D by doing (n_trials, n_channels * n_timepoints), allowing features to be extracted from the time domain data.

The timeFrequencyFeatures function loops over the trials and channels, computing a short-time Fourier transform and computes the average band power for each of the different frequency waves, alpha, beta, delta, gamma, and theta. This generates features from the time-frequency domain

The findTimeFrequencyFeatures function splits each trial into 4 and calls the timeFrequencyFeatures function on each window, allowing the model to learn from the power at different time windows within each trial.

The buildFeatures function creates the features using the timeDomainFeatures, timeFrequencyFeatures, and findTimeFrequencyFeatures functions for each subject for the machine learning model. 

The multipleSubjectEDA function plots trial counts per class, computes and plots the coefficient of variation of band power across subjects to measure subject to subject variability in signal, then plots a feature to class correlation matrix to visualize what features are most correlated with class.

The poolData function runs if the model type is pooled, and it assembles the feature matrix for the classifier model.

The train function builds the classifier model using Pipeline, following a scaling, PCA, then training a support vector classifier model on the data using a Stratified K Fold split, computing cross-validation accuracy and F1 score on the training set, then fits the pipeline on the full training set, computing test accuracy and F1 score on the test set, then plotting a confusion matrix for the test set.

The featureGroupImportance function runs if the model type is pooled, and reruns the model repeatedly while permuting a feature group, essentially creating random numbers for only one type of feature, allowing for analysis of what type of feature the model relies on the most.

The main function runs everything together, loading the data, preprocessing it, building features, EDA, training, and evaluation of feature importance, using the global settings to determine what to run.

The simplifications that I made for the project were cropping both the localizer and imagine MEG data to 1 second after stimulus onset, even though data was available for the imagine MEG data up to 5 seconds in order to make both of the localizer and imagine features have the same shape and that I used a more simple support vector classifier model instead of other deep learning approaches like a convolutional neural network.

Pooling the data gave me a cross-validation accuracy of 0.138, cross-validation F1 score of 0.137, testing accuracy of 0.166, and a testing F1 of 0.166. When performing feature importance analysis, permuting the time domain data dropped the accuracy of the model by 39.1% to 0.1019, barely above random guessing, meaning that the time domain features were most important in the pooled model, which is surprising given that the time domain features seem very noisy on the mean time-domain features plot for the apple class. Training on each subject individually gave me an average cross-validation accuracy of 0.1308, average cross-validation F1 score of  0.1213, average test accuracy of 0.1623, and average test F1 score of 0.1509. This means that the pooled training gave slightly better results than training on  the subjects individually. Based on the subject-to-subject variability analysis, gamma band power consistently had the highest coefficient of variation (CV) across subjects. This means gamma power differed the most from person to person, which helps explain why a model pooled across subjects is hard to train. CV measures variability between subjects, not how well a feature separates classes, so it does not by itself show that gamma is the most informative band for decoding. Based on the feature to class correlation matrix, many of the brain wave types had high correlations with each other, suggesting that some of the features were redundant and PCA would be useful. It also shows near-zero correlation between each band's average power and the class label. Because the class labels are categorical, a linear correlation with the label index is only a rough check, but it suggests that average band power alone carries little class information. That fits the permutation result above, where the time-domain features were the group the pooled model depended on most. Based on the confusion matrix, classes 3, 4, 7, and 9 had the most accurate predictions, corresponding with images of the brush, cake, desk, and mountain images.

Some challenges that I faced were that I had to learn how to use the MNE package in Python to read in the MEG data, learning how to train a classifier model with a lot of different classes using a Stratified K Fold split and cross validation to ensure that the distribution of classes in each training and testing set was equal and Pipeline to build the model, and how to do a permutation test on my model to determine feature importance. To solve these challenges, I looked up documentation, watched tutorial videos, and used AI to help with debugging. I also had to tone down on the amount of statistics that I calculated, as I realized that some of them would be redundant or unhelpful.

In the future, this model could be expanded by using a more advanced classifier model such as a convolutional neural network and creating better features such as using Riemannian geometry methods and not collapsing the time domain feature into one data point. 

To run the model, download the train folder with the .fif files, changing the DATA_ROOT to the path of the train folder. The model takes about 25 minutes to run fully for 15 subjects, so to limit the time I added settings under the path to modify what features are used, how many subjects to use for training, and what training mode to use. Changing useMultiWindow and useTimeFrequency to false saves the most time, as the short-time Fourier transform over all of the MEG signal channels takes a long time, with multiWindow additionally running 4 short-time Fourier transforms per trial. For my analysis I kept all of them true, using PCA with an retained variance of 0.75.

Plots:


<img width="401" height="367" alt="Screenshot 2026-08-27 214720" src="https://github.com/user-attachments/assets/b9910c5b-6e8a-4c3c-9b04-cded109a0f04" />
<img width="778" height="252" alt="Screenshot 2026-08-27 214713" src="https://github.com/user-attachments/assets/3a582bd2-13ce-4ca0-98e3-f65133fbec49" />
<img width="812" height="175" alt="Screenshot 2026-08-27 214704" src="https://github.com/user-attachments/assets/02c33542-846e-4254-99c1-7cf0c6176427" />



 

Example of individual confusion matrix


<img width="412" height="372" alt="Screenshot 2026-08-27 214725" src="https://github.com/user-attachments/assets/f368d154-09ec-40c2-9d0b-fafe327ef07f" />




Confusion matrix for pooled model


<img width="679" height="598" alt="Screenshot 2026-04-29 215021" src="https://github.com/user-attachments/assets/31548c12-5c21-42c2-9b5c-3489afcfdbeb" />



Feature Group Importance for pooled model


<img width="607" height="310" alt="image" src="https://github.com/user-attachments/assets/dfe235c5-67d4-427d-92fb-02b7ab1b377c" />

