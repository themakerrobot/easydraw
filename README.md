# easydraw · AI 그림 맞히기

제시어를 보고 20초 안에 그림을 그리면, AI가 그리는 동안 계속 맞혀 보는 웹 게임입니다.

**▶ 바로 하기: https://themakerrobot.github.io/easydraw/**

- 한 게임은 10판입니다(시작 화면에서 6·10·20판 중 선택). AI가 빨리 맞힐수록 점수가 높습니다(맞히면 100점 + 남은 초 × 5점).
- AI가 맞혀도 판이 바로 끝나지 않습니다. 맞힌 시간은 그때 기록되고, 그림을 마저 그린 뒤 펜을 2초 떼고 있거나 "다 그렸어요"를 누르면 다음 판으로 넘어갑니다.
- 그리는 동안 AI가 말합니다. "음… 달팽이? 아, 고양이!" 처럼요. 위 3개 후보는 막대로 보여 줍니다.
- 게임이 끝나면 **AI가 헷갈린 그림**과 그때 AI가 생각한 후보를 보여 줍니다.
- 🔊 버튼을 켜면 AI가 목소리로 말합니다(브라우저의 음성 합성, 한국어).
- 그림은 브라우저 안에서만 처리되며 어디에도 올라가지 않습니다. 모델은 처음 한 번 내려받아 브라우저에 보관합니다.

## AI 모델

[easydetect](https://github.com/themakerrobot/easydetect)의 `quickdraw-100` 분류 모델(`hub:quickdraw-100/ed-s-224-cls`)을 씁니다.

| 항목 | 값 |
|---|---|
| 클래스 | 교실용으로 고른 100가지 사물(동물, 음식, 집안 물건, 탈것, 날씨·자연, 몸, 도형) |
| 정확도 | top-1 0.924, top-5 0.980 (클래스당 검증 그림 200장) |
| 입력 | 224 × 224, 흰 바탕에 검은 선 |
| 파일 | [Hugging Face `leeyunjai/easydetect-hub`](https://huggingface.co/leeyunjai/easydetect-hub/tree/main/quickdraw-100/ed-s-224-cls)의 fp32 ONNX(약 7.8 MB) |
| 실행 | [ONNX Runtime Web](https://onnxruntime.ai/) 1.30 (WASM) |

그림은 easydetect 체험 페이지와 똑같이 선이 있는 부분만 잘라 가운데에 맞춘 뒤 모델에 넣습니다(`js/model.js`).
100개 클래스의 한국어 이름은 `js/names.js`에 있습니다.

## 파일

```
index.html      화면
css/style.css   THE MAKER 색상
js/game.js      게임 진행(라운드, 타이머, 점수, 결과)
js/model.js     모델 불러오기와 추론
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
