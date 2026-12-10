# Week 2 NLP Report: Voice of Customer

## 1. Input

- Reviews with written text: 40,748

## 2. Sentiment model

- Device: GPU
- Model: `lxyuan/distilbert-base-multilingual-cased-sentiments-student`
- Sentiment mix: positive 59.3%, negative 34.1%, neutral 6.5%
- 4-5 star reviews whose text is negative: 321 (hidden dissatisfaction)
- 1-2 star reviews whose text is positive: 2,546

## 3. Topics found in negative reviews (TF-IDF + NMF)

| Topic | Reviews | Top words |
|---|---|---|
| 7 | 3,464 | aguardando, agora, apenas, dois, nada, nota, recebi apenas, dia, duas, contato |
| 5 | 1,462 | veio, defeito, veio defeito, errado, veio errado, pedi, faltando, outro, veio faltando, cor |
| 1 | 1,407 | recebi, momento recebi, momento, agora recebi, recebi mercadoria, recebi apenas, avaliar, recebi outro, mercadoria, recebi errado |
| 4 | 1,217 | entrega, prazo, prazo entrega, demora, demora entrega, passou, passou prazo, atraso, dia, dias |
| 8 | 1,132 | qualidade, pessima, pessima qualidade, gostei, ruim, recomendo, baixa, material, foto, baixa qualidade |
| 3 | 807 | chegou, chegou prazo, agora chegou, prazo, nunca chegou, chegou apenas, mercadoria, quebrado, chegou quebrado, nunca |
| 2 | 803 | entregue, momento, entregue prazo, consta, momento entregue, consta entregue, entregue momento, prazo, entregue recebi, site |
| 6 | 546 | quero, dinheiro, volta, dinheiro volta, quero dinheiro, devolver, saber, receber, devolucao, quero devolver |

## 4. What customers complain about

| Aspect | Mentions | Complaints | Complaint rate | Avg stars | Late rate | Revenue in complaints |
|---|---|---|---|---|---|---|
| Delivery | 22,116 | 8,282 | 37.4% | 3.45 | 15.2% | R$ 1,683,602 |
| Wrong / missing item | 2,895 | 2,308 | 79.7% | 2.01 | 7.6% | R$ 520,235 |
| Seller service | 4,829 | 2,026 | 42.0% | 3.30 | 15.3% | R$ 441,461 |
| Product quality | 4,406 | 1,518 | 34.5% | 3.58 | 4.1% | R$ 240,830 |
| Refund / cancellation | 1,439 | 1,306 | 90.8% | 1.54 | 20.9% | R$ 264,852 |
| Price / value | 1,645 | 533 | 32.4% | 3.58 | 7.9% | R$ 98,577 |
| Packaging | 888 | 465 | 52.4% | 2.95 | 4.9% | R$ 93,339 |

### Main complaint per negative review (one label each)

- Delivery: 46.2%
- Wrong / missing item: 18.3%
- Other / general: 14.1%
- Product quality: 10.5%
- Refund / cancellation: 7.3%
- Seller service: 2.3%
- Price / value: 0.7%
- Packaging: 0.6%

## 5. Outputs

- reviews_nlp.csv
- aspect_long.csv
- aspect_summary.csv
- nmf_topics.csv