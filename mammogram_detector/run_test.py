from pipeline import MammogramDetector

detector = MammogramDetector()
result = detector.detect('Mammographie.png')

print(f'Detections: {result.count}')
for d in result.detections:
    print(f'  ({d.x}, {d.y}) - {d.confidence:.1%}')

detector.visualize(result, 'result.png', 'Mammographie.png')
print('Saved: result.png')

# Also generate video
detector.generate_video('Mammographie.png', 'exploration.mp4')

