# easydraw · AI 그림 맞히기

제시어를 보고 20초 안에 그림을 그리면, AI가 그리는 동안 계속 맞혀 보는 웹 게임입니다.
**가르치기** 페이지에서는 내가 정한 그림을 몇 장씩 그려서 AI에게 가르치고, 다시 그려서 맞혀 보게 할 수 있습니다.

**▶ 바로 하기: https://themakerrobot.github.io/easydraw/** · **가르치기: https://themakerrobot.github.io/easydraw/teach.html**

## 맞히기 게임

- 한 게임은 10판입니다(시작 화면에서 6·10·20판 중 선택). AI가 빨리 맞힐수록 점수가 높습니다(맞히면 100점 + 남은 초 × 5점).
- AI가 맞혀도 판이 바로 끝나지 않습니다. 맞힌 시간은 그때 기록되고, 그림을 마저 그린 뒤 펜을 2초 떼고 있거나 "다 그렸어요"를 누르면 다음 판으로 넘어갑니다.
- 그리는 동안 AI가 말합니다. "음… 달팽이? 아, 고양이!" 처럼요. 위 3개 후보는 막대로 보여 줍니다.
- 게임이 끝나면 **AI가 헷갈린 그림**과 그때 AI가 생각한 후보를 보여 줍니다.
- 🔊 버튼을 켜면 AI가 목소리로 말합니다(브라우저의 음성 합성, 한국어).
- 그림은 브라우저 안에서만 처리되며 어디에도 올라가지 않습니다. 모델은 처음 한 번 내려받아 브라우저에 보관합니다.

## 가르치기

1. 가르칠 것의 이름을 정합니다(최대 8가지). AI가 원래 모르는 것(용, 해골, 로봇…)으로 해 보면 차이가 잘 보입니다.
2. 하나씩 골라 그림을 그리고 **저장**합니다(Enter). 한 가지에 3~5장, 모양을 조금씩 바꿔 그리면 잘 배웁니다.
3. **맞혀 보기**로 바꿔 아무거나 그리면, AI가 배운 것 중에서 맞힙니다. "가르치기 전의 AI라면 무엇이라고 했을지"도 함께 보여 줍니다.
4. 틀리면 정답 버튼을 눌러 그 그림을 바로 가르칠 수 있습니다.

가르친 내용은 브라우저(localStorage)에 남고, **파일로 저장/불러오기**로 다른 기기나 친구와 나눌 수 있습니다.

### 어떻게 배우나요

모델을 다시 학습하지는 않습니다. 분류 모델의 마지막 층 바로 앞(평균 풀링 뒤)에서 그림을 **숫자 1024개**(특징 벡터)로 바꿔 기억하고,
가르친 것마다 그 평균을 냅니다. 새 그림은 평균과 방향이 가장 비슷한(코사인 유사도) 것으로 맞힙니다. 비교 전에 제곱근을 씌우고 길이를 1로 맞춥니다(`js/teach.js`).

모델이 배운 100가지에 **없는** Quick, Draw! 클래스로 잰 정확도(다른 사람이 그린 그림, 40회 평균):

| 가르친 것 | 1장씩 | 3장씩 | 5장씩 | 10장씩 |
|---|---|---|---|---|
| 3가지 | 0.75 | 0.88 | 0.90 | 0.93 |
| 5가지 | 0.66 | 0.80 | 0.86 | 0.89 |
| 10가지 | 0.54 | 0.72 | 0.76 | 0.81 |

배운 것이 아닌 그림을 "모르는 그림"으로 걸러내지는 못합니다. 늘 배운 것 중 가장 비슷한 것을 고릅니다.

## AI 모델

[easydetect](https://github.com/themakerrobot/easydetect)의 `quickdraw-100` 분류 모델(`hub:quickdraw-100/ed-s-224-cls`)을 씁니다.

| 항목 | 값 |
|---|---|
| 클래스 | 교실용으로 고른 100가지 사물(동물, 음식, 집안 물건, 탈것, 날씨·자연, 몸, 도형) |
| 정확도 | top-1 0.924, top-5 0.980 (클래스당 검증 그림 200장) |
| 입력 | 224 × 224, 흰 바탕에 검은 선 |
| 파일 | `models/quickdraw-100-feat.onnx`: [Hugging Face `leeyunjai/easydetect-hub`](https://huggingface.co/leeyunjai/easydetect-hub/tree/main/quickdraw-100/ed-s-224-cls)의 fp32 ONNX(약 7.8 MB)에 특징 벡터 출력 `feat`(1024)만 더한 것. `probs`는 원본과 같습니다 |
| 실행 | [ONNX Runtime Web](https://onnxruntime.ai/) 1.30 (WASM) |

그림은 easydetect 체험 페이지와 똑같이 선이 있는 부분만 잘라 가운데에 맞춘 뒤 모델에 넣습니다(`js/model.js`).
100개 클래스의 한국어 이름은 `js/names.js`에 있습니다.

## 파일

```
index.html      게임 화면
teach.html      가르치기 화면
css/style.css   THE MAKER 색상
js/game.js      게임 진행(라운드, 타이머, 점수, 결과)
js/teach.js     가르치기(특징 벡터 저장, 평균, 코사인 비교, 파일 저장/불러오기)
js/model.js     모델 불러오기와 추론
models/         ONNX 모델과 클래스 이름
js/names.js     한국어 클래스 이름, 조사(을/를) 처리
```

빌드 과정이 없는 정적 사이트입니다. 로컬에서는 아무 정적 서버로나 열면 됩니다.

```bash
python3 -m http.server 8000
```

## 라이선스와 출처

- 코드: Apache-2.0 (`LICENSE`)
- 학습 데이터: [The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  J. Jongejan, H. Rowley, T. Kawashima, J. Kim, N. Fox-Gieg. *The Quick, Draw! A.I. Experiment.* quickdraw.withgoogle.com, 2016.
- 모델: easydetect (Apache-2.0, D-FINE · PP-HGNetV2 기반)

easydraw는 THE MAKER가 만든 독립 프로젝트이며 Google과 관련이 없습니다.
