# NOVA Mobile — iPhone / iPad ローカルAI計画

## 目的
NOVAをiPhoneとiPadの両方で使える、端末内推論対応のAIアプリにする。会話データとモデル推論は原則として端末内で処理し、通常の会話に外部AI APIキーを要求しない。

## 採用方針
- アプリUI: SwiftUI（iPhone / iPad共通）
- ローカル推論: llama.cpp の iOS向けXCFramework
- モデル形式: GGUF。モデル本体はGitリポジトリへコミットせず、アプリ内ストレージへ別途保存する
- Web検索: 既存NOVA 1.8のFreeSerp連携を、オンライン時だけ利用できる別機能として設計
- 検索要約: 検索結果のタイトル・スニペット・URLをローカルLLMへ渡し、要約と出典を表示する

## 開発の段階
1. iOSアプリの土台とSwiftUIチャット画面を作る
2. llama.cppを組み込み、端末内の小型GGUFモデルを読み込む
3. ストリーミング応答、会話履歴、モデル読み込みエラー処理を追加する
4. iPhoneとiPadの実機でメモリ使用量・速度・安定性を確認する
5. FreeSerp検索を接続し、検索結果の要約と出典表示を追加する

## 重要な制約
- iOSアプリのビルド・実機インストールには、基本的にmacOS上のXcodeとAppleの署名設定が必要。GitHub CodespacesだけではiPhone/iPadへ直接インストールできる完成アプリを作れない。
- iPhoneとiPadで利用できるモデルサイズは端末のメモリや世代に依存する。まず小さな量子化モデルで実機検証し、対応モデルを決める。
- GGUFモデルは大容量になり得るため、Git履歴には含めない。利用者がアプリ内で取得・選択できる設計にする。
- オフラインで使えるのは端末にモデルが保存済みの場合。Web検索はインターネット接続が必要。
- NOVA 1.7の小規模な文字生成モデルは残し、ローカルLLMを新しい推論バックエンドとして追加する。

## 参考実装
- llama.cpp公式SwiftUIサンプル: https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.swiftui
- llama.cpp Swift package: https://github.com/mattt/llama.swift

## 現在の状態
設計段階。iOSアプリの実装・ビルド・実機テストはまだ行っていない。
