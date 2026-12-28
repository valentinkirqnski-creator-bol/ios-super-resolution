#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Speed test of burst super-resolution networks on this phone (Resources/bsrt): BSRT small (MIT, see BSRT_LICENSE.txt)
/// with our light alignment block, stage by stage, and two UNTRAINED compact networks. It changes no photo: once per app start, some
/// seconds after the first photo is saved, it runs each network on made-up numbers and writes the times to
/// Documents/HHSR Debug Logs/"BSRT speed test <date>.txt".
@interface BSRTSpeedTest : NSObject
/// Runs the test in the background, the first time it is called; later calls do nothing. iOS 16 and later.
+ (void)runOnce;
/// A new shot starts: a test under way stops after its current tile (and runs again after that shot).
+ (void)cancel;
@end

NS_ASSUME_NONNULL_END
