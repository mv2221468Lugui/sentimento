# Pulso — Estúdio de Sentimento
Trabalho final de NLP · UniFECAF · Matheus Vicente

Classifica textos em português como negativos, neutros ou positivos. A interface tem
um visualizador e converte as três pontuações em volumes de três frequências usando
Web Audio. Cada análise roda no navegador após o download dos pesos e do runtime.
A duração, as frequências e as cores são escolhas de visualização.

## Executar
- Site: na pasta do projeto, execute `python -m http.server 8000 --directory dist`
  e abra http://localhost:8000. A primeira análise baixa cerca de 300 MB de
  artefatos, incluindo pesos e tokenizador. Use uma conexão estável e aguarde
  a inicialização antes de começar a apresentação.
- Colab: carregue `Pulso_Colab.ipynb` em https://colab.research.google.com/ e
  selecione **Executar tudo**. O notebook já contém os dados e o código de avaliação.
- Avaliação local: instale `pip install -r requirements.txt` e execute
  `python avaliar.py`.

## Decisões
- Modelo [Cardiff NLP XLM-RoBERTa](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment),
  ajustado para classificar textos de redes sociais em oito línguas, incluindo
  português. Usamos os pesos previamente ajustados e avaliamos sem novo treino.
- A [conversão ONNX](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX)
  usa pesos quantizados em 8 bits. A variante reduz o arquivo de ~1,11 GB
  para ~279 MB; eventual impacto na qualidade exigiria comparar com a versão FP32.
- O texto mantém acentos, caixa, emojis e pontuação. O pré-processamento remove
  espaços externos. A entrada aceita 500 unidades UTF-16 para limitar textos
  longos, e o tokenizador usa o limite do modelo de 512 tokens.
- A classe vem do maior valor após softmax. O F1 macro dá o mesmo peso a cada
  classe. A matriz de confusão mostra quais rótulos o modelo confunde.
- Os 36 exemplos autorais, 12 por classe, são usados apenas para avaliação.
  A amostra é pequena, construída manualmente e tem mais casos diretos que
  mistos e irônicos, o que limita conclusões sobre desempenho fora desse conjunto.

## Avaliação observada

32 acertos em 36 frases (88,9% de acurácia) e F1 macro de 0,883.
O modelo acertou 8/12 negativas, 12/12 neutras e 12/12 positivas.
As três ironias negativas foram classificadas como positivas.

## Apresentação
1. Abra o notebook já executado. Mostre os dados, a tokenização e a avaliação.
2. Explique a escolha do modelo pronto e a quantização.
3. No site, digite uma frase inédita. Compare as três pontuações e reproduza o som.
4. Clique em **Fixar como frase A**, analise uma segunda frase e compare as pontuações em pontos percentuais. Use **Ouvir A e B** para reproduzir os dois resultados em sequência. Uma dupla para o teste é “Gostei do atendimento” e “Não gostei do atendimento”.
5. Teste uma ironia e compare a leitura humana com a previsão.
6. Divida os blocos entre os integrantes conforme o tamanho do grupo.

## Áudio

Use **Testar som** antes da apresentação. O player permite repetir o áudio e o link salva a versão WAV.

## Desafio para a apresentação

Abra **A turma contra o modelo**. Leia a frase irônica e registre um voto
por participante usando os três botões. Revele a decisão quando a turma
terminar. Os votos são registrados no mesmo dispositivo durante a rodada.
A coincidência com o modelo descreve a votação e serve para discussão.

Clique em **Editar frase e comparar**. A frase original fica fixada como
A. Reescreva sem ironia, por exemplo “Fiquei irritado. Esperei uma hora e
meu pedido não chegou.” Analise a nova frase para obter B, comparar as
pontuações e ouvir os dois resultados.

## Processo para mostrar na apresentação

No Colab, mostre o conjunto de avaliação, a tokenização, o modelo e as métricas.
No site, analise “Gostei do produto, mas a entrega atrasou”. O painel registra
a preparação, o tempo de tokenização e inferência após o carregamento, as
pontuações e o resultado por trecho. As sugestões de assunto usam palavras-chave.
Finalize com a turma votando numa frase irônica antes de revelar a classificação.

## Leitura em voz alta

Após analisar uma frase, use **Áudio da análise → Ler resultado em voz alta**. O player usa os arquivos WAV em `dist/voz`.
