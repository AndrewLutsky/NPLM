""" Method to implement and interface nltk with torch """

import nltk
from nltk.lm import KneserNeyInterpolated
from collections.Counter
class CustomNltk:
    def __init__(self, order):
        self.trigram = KneserNeyInterpolated( order)

    def train(self, corpus):
        self.trigram.fit(corpus)
        return


    def forward(self, context, word):

        return 

# I took a lot of info from here https://web.stanford.edu/~jurafsky/slp3/3.pdf.
class DeletedInterpolation:
    def __init__(self, 
