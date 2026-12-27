#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Speed test of the learned robustness network (Resources/learned_rob, Core ML) on the Neural Engine. It changes no
/// photo: once per app start, some seconds after the first photo is saved, it times the network on made-up numbers,
/// written in several ways that give the same weights (tile sizes, layer types), and writes the times to
/// Documents/HHSR Debug Logs/"Neural Engine speed test <date>.txt".
@interface NESpeedTest : NSObject
/// Runs the test in the background, the first time it is called; later calls do nothing. iOS 16 and later.
+ (void)runOnce;
/// A new shot starts: a test under way stops after its current tile (and runs again after that shot).
+ (void)cancel;
@end

NS_ASSUME_NONNULL_END
