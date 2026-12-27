// UNTESTED: written on Linux, never compiled or run on a Mac.
//
// The tray icon on macOS: an NSStatusItem behind the same C functions as tray_linux.c.
//
// AppKit accepts changes only on the main thread, so they are queued there. The app must run
// NSApplication on its main thread (lad.tray itself does not); until then nothing is shown. A click
// on the icon opens the menu, as is usual on macOS, so ACTIVATED (0) never occurs.

#import <AppKit/AppKit.h>
#include <stdint.h>
#include <string.h>

enum { STOPPED = -1 }; // a positive result is a menu item

static const unsigned char icon_png[] = {
#embed "icon.png"
};

@interface LadTray : NSObject
@property(nonatomic) uint64_t identifier;
@property(nonatomic, copy) NSString *title;
@property(nonatomic) NSStatusItem *item; // main thread only
@property(nonatomic) NSCondition *changed; // guards the two below
@property(nonatomic) NSMutableArray<NSNumber *> *events;
@property(nonatomic) BOOL stopped;
@end

@implementation LadTray

- (void)showWithLabels:(NSArray<NSString *> *)labels {
    NSImage *icon = [[NSImage alloc] initWithData:[NSData dataWithBytes:icon_png
                                                                 length:sizeof icon_png]];
    icon.size = NSMakeSize(18, 18);
    NSMenu *menu = [[NSMenu alloc] initWithTitle:self.title];
    [labels enumerateObjectsUsingBlock:^(NSString *label, NSUInteger index, BOOL *stop) {
        (void)stop;
        if (label.length == 0) {
            [menu addItem:NSMenuItem.separatorItem];
            return;
        }
        NSMenuItem *entry = [[NSMenuItem alloc] initWithTitle:label
                                                       action:@selector(chosen:)
                                                keyEquivalent:@""];
        entry.target = self;
        entry.tag = (NSInteger)index + 1;
        [menu addItem:entry];
    }];
    self.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSSquareStatusItemLength];
    self.item.button.image = icon;
    self.item.button.toolTip = self.title;
    self.item.button.accessibilityLabel = self.title;
    self.item.menu = menu;
}

- (void)chosen:(NSMenuItem *)entry {
    [self.changed lock];
    [self.events addObject:@(entry.tag)];
    [self.changed signal];
    [self.changed unlock];
}

@end

// The open trays by id, so a late call from another task finds nothing instead of freed memory.
static NSMutableDictionary<NSNumber *, LadTray *> *trays;
static uint64_t last_id;

static NSString *text_from(const char *bytes, size_t length) {
    return [[NSString alloc] initWithBytes:bytes length:length encoding:NSUTF8StringEncoding] ?: @"";
}

static LadTray *tray_with_id(uint64_t identifier) {
    @synchronized(LadTray.class) {
        return trays[@(identifier)];
    }
}

// The handle of a tray is its id.
uint64_t lad_tray_open(const char *address, size_t address_len, const char *title,
                       size_t title_len, const char *menu, size_t menu_len, char *reason,
                       size_t reason_cap) {
    (void)address, (void)address_len, (void)reason, (void)reason_cap;
    @autoreleasepool {
        LadTray *tray = [LadTray new];
        tray.title = text_from(title, title_len);
        tray.changed = [NSCondition new];
        tray.events = [NSMutableArray new];
        NSMutableArray<NSString *> *labels = [NSMutableArray new];
        for (const char *at = menu; at < menu + menu_len; at += strlen(at) + 1)
            [labels addObject:text_from(at, strlen(at))];
        @synchronized(LadTray.class) {
            if (!trays) trays = [NSMutableDictionary new];
            tray.identifier = ++last_id;
            trays[@(tray.identifier)] = tray;
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            [tray showWithLabels:labels];
        });
        return tray.identifier;
    }
}

int32_t lad_tray_next(uint64_t handle) {
    @autoreleasepool {
        LadTray *tray = tray_with_id(handle);
        int32_t result = STOPPED;
        [tray.changed lock];
        while (!tray.stopped && tray.events.count == 0) [tray.changed wait];
        if (!tray.stopped) {
            result = tray.events.firstObject.intValue;
            [tray.events removeObjectAtIndex:0];
        }
        [tray.changed unlock];
        return result;
    }
}

void lad_tray_close(uint64_t handle) {
    @autoreleasepool {
        LadTray *tray = tray_with_id(handle);
        @synchronized(LadTray.class) {
            [trays removeObjectForKey:@(handle)];
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            if (tray.item) [NSStatusBar.systemStatusBar removeStatusItem:tray.item];
            tray.item = nil;
        });
    }
}

uint64_t lad_tray_id(uint64_t handle) {
    return handle;
}

void lad_tray_set_status(uint64_t identifier, bool attention, const char *text, size_t text_len) {
    (void)attention; // the menu bar has no such state
    @autoreleasepool {
        LadTray *tray = tray_with_id(identifier);
        NSString *tip = [NSString stringWithFormat:@"%@: %@", tray.title, text_from(text, text_len)];
        dispatch_async(dispatch_get_main_queue(), ^{
            tray.item.button.toolTip = tip;
        });
    }
}

void lad_tray_stop(uint64_t identifier) {
    @autoreleasepool {
        LadTray *tray = tray_with_id(identifier);
        [tray.changed lock];
        tray.stopped = YES;
        [tray.changed broadcast];
        [tray.changed unlock];
    }
}
