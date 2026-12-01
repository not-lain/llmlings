# Quizzes

The quizzes check that the pieces from several topics fit together.
Each one mixes a few topics and asks you to rebuild parts of them from memory, in a slightly new setting.
There is little new material, so if you get stuck, go back to the exercises the quiz names.
Try a quiz once you have finished the topics it covers.

## Exercises

- `quiz1.py`: from raw text to input embeddings: encode "The Verdict", cut it into windows, and embed a batch (topics 01 to 04).
- `quiz2.py`: wire a pre-norm transformer block from given parts, then count a GPT model's parameters with and without weight tying (topics 05 and 06).
- `quiz3.py`: train a tiny GPT with warmup, cosine decay and gradient clipping, then sample from it with temperature and top-k (topics 07 to 10).
- `quiz4.py`: build a LoRA classifier from a GPT model, train it on the last token, and measure its accuracy (topics 11 to 13).
- `quiz5.py`: a Llama 3 transformer block, its KV cache size, and turning a dense feed forward layer into a mixture of experts (topics 14 to 17).

## Further information

- [Chapter 2 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [Chapter 4 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb)
- [Chapter 5 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [Chapter 6 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb)
- [Appendix E notebook (LoRA)](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb)
- [The finished Llama 3 code](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py)
