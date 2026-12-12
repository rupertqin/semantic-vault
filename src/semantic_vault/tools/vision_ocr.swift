// 最小 OCR CLI: 用 macOS Vision(VNRecognizeTextRequest) 识别图片文字, 输出 JSON Lines。
//
// 用法: vision_ocr [--langs zh-Hans,en-US] <image> [image ...]
// 输出: 每张图一行
//   {"path":"...","width":1920,"height":1080,"lines":[{"text":"..","confidence":0.9,
//    "x":0.1,"y":0.2,"w":0.3,"h":0.04}]}
// 坐标为 Vision 归一化坐标(0~1), 原点在**左下角**; 失败时输出 {"path":..,"error":..}。
//
// 无第三方依赖, 由 ocr.py 用 swiftc 编译到缓存目录, 不引入 pip 包。

import Foundation
import ImageIO
import Vision

func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
          let text = String(data: data, encoding: .utf8) else { return }
    print(text)
    fflush(stdout)
}

func loadImage(_ path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let src = CGImageSourceCreateWithURL(url, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

let args = Array(CommandLine.arguments.dropFirst())
var langs = ["zh-Hans", "en-US"]
var paths: [String] = []
var i = 0
while i < args.count {
    if args[i] == "--langs", i + 1 < args.count {
        langs = args[i + 1].split(separator: ",").map { String($0) }
        i += 2
        continue
    }
    paths.append(args[i])
    i += 1
}

if paths.isEmpty {
    FileHandle.standardError.write(Data("usage: vision_ocr [--langs a,b] <image>...\n".utf8))
    exit(2)
}

for path in paths {
    guard let image = loadImage(path) else {
        emit(["path": path, "error": "cannot load image"])
        continue
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = langs
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    do {
        try handler.perform([request])
    } catch {
        emit(["path": path, "error": "vision failed: \(error.localizedDescription)"])
        continue
    }
    var lines: [[String: Any]] = []
    for case let obs as VNRecognizedTextObservation in (request.results ?? []) {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        lines.append([
            "text": candidate.string,
            "confidence": Double(candidate.confidence),
            "x": Double(box.origin.x),
            "y": Double(box.origin.y),
            "w": Double(box.size.width),
            "h": Double(box.size.height),
        ])
    }
    emit([
        "path": path,
        "width": image.width,
        "height": image.height,
        "lines": lines,
    ])
}
