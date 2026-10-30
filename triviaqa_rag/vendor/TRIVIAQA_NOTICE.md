# TriviaQA upstream notice

The files under `triviaqa/` are vendored from
`https://github.com/mandarjoshi90/triviaqa` at commit
`51b53595131828a00a1fed09cca9c87f512090e2`.

`evaluation/triviaqa_evaluation.py` is the original official TriviaQA v1.0
evaluation script. Its upstream Git blob SHA is
`b67ffcda2fc1af0616a427dc3280aa4189aef7db`.
Its vendored file SHA-256 is
`51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682`.

The upstream repository metadata identifies its license as Apache-2.0:
`https://github.com/mandarjoshi90/triviaqa`. The script itself states that it
extends the official SQuAD v1.1 evaluation script. Local code copies the
upstream scorer unchanged and supplies the two small `utils` modules it imports.

The pinned upstream commit does not contain a standalone license file. The full
canonical Apache-2.0 text is therefore preserved as
`triviaqa_rag/vendor/LICENSE-APACHE-2.0`, downloaded from
`https://www.apache.org/licenses/LICENSE-2.0.txt`. Its SHA-256 is
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.

