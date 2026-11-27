"""Avalia em CPU a mesma versão ONNX usada pelo navegador."""
from pathlib import Path
import json

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tokenizers import Tokenizer

REPO = "onnx-community/twitter-xlm-roberta-base-sentiment-ONNX"
REVISION = "3112e85dea04f0019bf01282916588e3c9dd9bc8"
LABELS = ["negative", "neutral", "positive"]
ROOT = Path(__file__).resolve().parent


def carregar_modelo(pasta=None):
    pasta = Path(pasta or snapshot_download(
        REPO, revision=REVISION,
        allow_patterns=["config.json", "tokenizer.json", "onnx/model_quantized.onnx"],
    ))
    labels = json.loads((pasta / "config.json").read_text())["id2label"]
    tokenizer = Tokenizer.from_file(str(pasta / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(pasta / "onnx/model_quantized.onnx"),
        sess_options=options, providers=["CPUExecutionProvider"],
    )
    return tokenizer, session, labels


def prever(textos, tokenizer, session, labels):
    resultados = []
    for texto in textos:
        tokens = tokenizer.encode(texto.strip())
        tensores = {"input_ids": tokens.ids, "attention_mask": tokens.attention_mask,
                    "token_type_ids": tokens.type_ids}
        inputs = {item.name: np.asarray([tensores[item.name]], dtype=np.int64)
                  for item in session.get_inputs()}
        logits = session.run(None, inputs)[0][0]
        exp = np.exp(logits - logits.max())
        scores = exp / exp.sum()
        resultados.append(labels[str(int(scores.argmax()))].lower())
    return resultados


def avaliar(dados, tokenizer, session, labels):
    resultado = dados.assign(previsto=prever(dados.texto, tokenizer, session, labels))
    verdade = resultado.classe
    previsto = resultado.previsto
    print(f"Acurácia: {accuracy_score(verdade, previsto):.3f}")
    print(f"F1 macro: {f1_score(verdade, previsto, labels=LABELS, average='macro'):.3f}")
    print(classification_report(verdade, previsto, labels=LABELS, zero_division=0))
    matriz = pd.DataFrame(confusion_matrix(verdade, previsto, labels=LABELS),
                          index=LABELS, columns=LABELS)
    return resultado, matriz


if __name__ == "__main__":
    dados = pd.read_csv(ROOT / "avaliacao.csv")
    resultado, matriz = avaliar(dados, *carregar_modelo())
    print(matriz)
    print(resultado[resultado.classe != resultado.previsto].to_string(index=False))
