## Neural Probabilistic Language Models


This is a reproduction of the seminal paper from 2003 that iterated on n-gram models in NLP, *A neural probabilistic language model*. 
The original paper can be found [here](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf).

### SETUP
To setup this project you need to install and compile SRILM. This is available [here](http://www.speech.sri.com/projects/srilm/download.html).

Please place the tar file into the SRILM folder.

```
mv ~/Downloads/srilm-1.7.3.tar.gz ./SRILM/
tar -xvzf srilm-1.7.3.tar.gz
cd srilm-1.7.3
```

Now we need to add srilm to the path. You can add this to your ``.bashrc`` or your ``.zshrc``.




### 
### TODO
- fix pylint and formatting for all python files
- generate benchmarks and compare to original paper
- Add Train and Eval fxns to main
