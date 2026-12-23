HumAIn---Taxonomy-Classification

The aim of the project is to predict the tags (a.k.a. keywords, topics, summaries) of a question, given only the question text and its title. The dataset consists of 6M+ of ‘Title’, ‘Body’ and ‘Tags’ of the questions posted on StackOverflow. From disparate stack exchange sites, containing a mix of both technical and non-technical questions. Using the Binary Relevance method with a One vs Rest logistic regression, the best model reached a micro-averaged F1 of 0.49 on held-out questions (500 most common tags). An earlier version of this README said "more than 94% accuracy"; no result in the notebook supports that, so it's been removed.
This repo contains my implementation of the Taxonomy Classification problem 

You will need to install the following modules to run this code successfully. The entire code is written in Python3


(1) Pandas

(2) Numpy

(3) Matplotlib

(4) Sqlite

(5) Seaborn

(6) Wordcloud

(7) Sqlalchemy

(8) NLTK libraries

(9) Sklearn packages
