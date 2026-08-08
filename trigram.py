""" Method to implement and interface nltk with torch """

import nltk
from nltk.lm import KneserNeyInterpolated

class CustomNltk:
    def __init__(self):
        pass

    def train(self, corpus, order = 3):
        trigram = KneserNeyInterpolated(corpus, order)
        return


    def forward(self, context, word):
        return
