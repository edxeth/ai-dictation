// The tray icon on Linux: org.kde.StatusNotifierItem for the icon and com.canonical.dbusmenu for its
// menu, over D-Bus.
//
// libdbus-1 was chosen over sd-bus: systems without systemd have it too, and every desktop with a
// session bus depends on it. It is loaded on first use, so the app also starts without it.
//
// There is no thread here. lad_tray_next, called by the owner, runs all D-Bus work and sleeps in
// poll. Other threads only leave a new status or a stop in the struct and wake it with an eventfd.
//
// libdbus reports only a lack of memory from the functions that build messages. Those results are
// ignored: the bar then misses one answer.

#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <dbus/dbus.h>

#define APP_ID "local-ai-dictation"
#define ITEM_PATH "/StatusNotifierItem"
#define ITEM_INTERFACE "org.kde.StatusNotifierItem"
#define MENU_PATH "/MenuBar"
#define MENU_INTERFACE "com.canonical.dbusmenu"
#define WATCHER "org.kde.StatusNotifierWatcher"

enum { ACTIVATED = 0, STOPPED = -1, LOST = -2 }; // a positive result is a menu item

#define DBUS_FUNCTIONS(X)                                                                          \
    X(dbus_error_init) X(dbus_error_free) X(dbus_bus_get_private) X(dbus_bus_register)             \
    X(dbus_bus_add_match) X(dbus_connection_open_private) X(dbus_connection_close)                 \
    X(dbus_connection_unref) X(dbus_connection_set_exit_on_disconnect)                             \
    X(dbus_connection_set_change_sigpipe) X(dbus_connection_get_unix_fd)                           \
    X(dbus_connection_get_is_connected) X(dbus_connection_get_dispatch_status)                     \
    X(dbus_connection_dispatch) X(dbus_connection_read_write)                                      \
    X(dbus_connection_has_messages_to_send) X(dbus_connection_add_filter)                          \
    X(dbus_connection_register_object_path) X(dbus_connection_send) X(dbus_message_unref)          \
    X(dbus_message_new_method_call) X(dbus_message_new_method_return) X(dbus_message_new_signal)   \
    X(dbus_message_new_error) X(dbus_message_set_no_reply) X(dbus_message_set_auto_start)          \
    X(dbus_message_get_no_reply) X(dbus_message_get_type) X(dbus_message_get_path)                 \
    X(dbus_message_is_signal) X(dbus_message_is_method_call)                                       \
    X(dbus_message_get_args) X(dbus_message_append_args) X(dbus_message_iter_init)                 \
    X(dbus_message_iter_init_append) X(dbus_message_iter_append_basic)                             \
    X(dbus_message_iter_append_fixed_array) X(dbus_message_iter_open_container)                    \
    X(dbus_message_iter_close_container) X(dbus_message_iter_get_arg_type)                         \
    X(dbus_message_iter_get_basic) X(dbus_message_iter_recurse) X(dbus_message_iter_next)

#define FIELD(name) __typeof__(name) *name;
static struct { DBUS_FUNCTIONS(FIELD) } bus;
static bool bus_loaded;
static pthread_once_t bus_once = PTHREAD_ONCE_INIT;

static void load_bus(void) {
    void *handle = dlopen("libdbus-1.so.3", RTLD_NOW | RTLD_LOCAL);
    bool ok = handle != NULL;
#define LOAD(name) ok = ok && (*(void **)&bus.name = dlsym(handle, #name));
    DBUS_FUNCTIONS(LOAD)
    // By default libdbus ignores SIGPIPE for the whole process, and child processes inherit that.
    if (ok) bus.dbus_connection_set_change_sigpipe(FALSE);
    bus_loaded = ok;
}

struct tray {
    // Set by open and then used only by the owner's thread.
    DBusConnection *connection;
    int fd;
    char *title;
    char **labels; // D-Bus form; an empty label is a separator
    int32_t label_count;
    char service[64];
    bool attention;
    char *status;
    int32_t events[16]; // one message can hold several clicks
    unsigned event_count;

    uint64_t id;
    int wake;
    // Guarded by trays_lock.
    struct tray *next;
    char *new_status; // NULL while the status is unchanged
    bool new_attention, stopped;
};

// The open trays. Remote handles go through this list, so a late one cannot reach freed memory.
static struct tray *trays;
static uint64_t last_id;
static pthread_mutex_t trays_lock = PTHREAD_MUTEX_INITIALIZER;

static bool is(const char *a, const char *b) {
    return strcmp(a, b) == 0;
}

// --- Writing values --------------------------------------------------------------------------

static void put(DBusMessageIter *to, int type, const void *value) {
    bus.dbus_message_iter_append_basic(to, type, value);
}

static void put_text(DBusMessageIter *to, const char *text) {
    put(to, DBUS_TYPE_STRING, &text);
}

static void open_in(DBusMessageIter *to, int type, const char *signature, DBusMessageIter *inner) {
    bus.dbus_message_iter_open_container(to, type, signature, inner);
}

static void close_in(DBusMessageIter *to, DBusMessageIter *inner) {
    bus.dbus_message_iter_close_container(to, inner);
}

static const unsigned char icon_24[] = {
#embed "icon-24.argb"
};
static const unsigned char icon_48[] = {
#embed "icon-48.argb"
};

static void put_pixmap(DBusMessageIter *to, int32_t size, const unsigned char *argb, int bytes) {
    DBusMessageIter pixmap, data;
    open_in(to, DBUS_TYPE_STRUCT, NULL, &pixmap);
    put(&pixmap, DBUS_TYPE_INT32, &size);
    put(&pixmap, DBUS_TYPE_INT32, &size);
    open_in(&pixmap, DBUS_TYPE_ARRAY, "y", &data);
    bus.dbus_message_iter_append_fixed_array(&data, DBUS_TYPE_BYTE, &argb, bytes);
    close_in(&pixmap, &data);
    close_in(to, &pixmap);
}

static void put_pixmaps(DBusMessageIter *to, bool with_icon) {
    DBusMessageIter list;
    open_in(to, DBUS_TYPE_ARRAY, "(iiay)", &list);
    if (with_icon) {
        put_pixmap(&list, 24, icon_24, sizeof icon_24);
        put_pixmap(&list, 48, icon_48, sizeof icon_48);
    }
    close_in(to, &list);
}

// --- Properties ------------------------------------------------------------------------------

#define ITEM_PROPERTIES(X)                                                                         \
    X("Category", "s") X("Id", "s") X("Title", "s") X("Status", "s") X("WindowId", "i")            \
    X("IconName", "s") X("IconPixmap", "a(iiay)") X("OverlayIconName", "s")                        \
    X("OverlayIconPixmap", "a(iiay)") X("AttentionIconName", "s")                                  \
    X("AttentionIconPixmap", "a(iiay)") X("AttentionMovieName", "s")                               \
    X("ToolTip", "(sa(iiay)ss)") X("ItemIsMenu", "b") X("Menu", "o")
#define MENU_PROPERTIES(X) X("Version", "u") X("TextDirection", "s") X("Status", "s")

struct property { const char *name, *signature; };
#define ROW(name, signature) {name, signature},
static const struct property item_properties[] = {ITEM_PROPERTIES(ROW){}};
static const struct property menu_properties[] = {MENU_PROPERTIES(ROW){}};

static const char *item_status(const struct tray *t) {
    // A "Passive" item is hidden by some bars, so an idle app is "Active" too.
    return t->attention ? "NeedsAttention" : "Active";
}

static void put_item_value(DBusMessageIter *to, const struct tray *t, const char *name) {
    if (is(name, "IconPixmap") || is(name, "AttentionIconPixmap")) {
        put_pixmaps(to, true);
    } else if (is(name, "OverlayIconPixmap")) {
        put_pixmaps(to, false);
    } else if (is(name, "ToolTip")) {
        DBusMessageIter tip;
        open_in(to, DBUS_TYPE_STRUCT, NULL, &tip);
        put_text(&tip, "");
        put_pixmaps(&tip, false);
        put_text(&tip, t->title);
        put_text(&tip, t->status);
        close_in(to, &tip);
    } else if (is(name, "ItemIsMenu")) {
        put(to, DBUS_TYPE_BOOLEAN, &(dbus_bool_t){FALSE});
    } else if (is(name, "WindowId")) {
        put(to, DBUS_TYPE_INT32, &(int32_t){0});
    } else if (is(name, "Menu")) {
        put(to, DBUS_TYPE_OBJECT_PATH, &(const char *){MENU_PATH});
    } else {
        put_text(to, is(name, "Category") ? "ApplicationStatus"
                     : is(name, "Id")     ? APP_ID
                     : is(name, "Title")  ? t->title
                     : is(name, "Status") ? item_status(t)
                                          : "");
    }
}

static void put_menu_value(DBusMessageIter *to, const char *name) {
    if (is(name, "Version")) put(to, DBUS_TYPE_UINT32, &(uint32_t){3});
    else put_text(to, is(name, "TextDirection") ? "ltr" : "normal");
}

static void put_property(DBusMessageIter *to, const struct tray *t, bool menu,
                         const struct property *p) {
    DBusMessageIter value;
    open_in(to, DBUS_TYPE_VARIANT, p->signature, &value);
    if (menu) put_menu_value(&value, p->name);
    else put_item_value(&value, t, p->name);
    close_in(to, &value);
}

// Each returns the answer to one method call.

static DBusMessage *invalid(DBusMessage *call, const char *text) {
    return bus.dbus_message_new_error(call, DBUS_ERROR_INVALID_ARGS, text);
}

static DBusMessage *get_property(const struct tray *t, DBusMessage *call, bool menu) {
    const char *interface, *name;
    if (!bus.dbus_message_get_args(call, NULL, DBUS_TYPE_STRING, &interface, DBUS_TYPE_STRING,
                                   &name, DBUS_TYPE_INVALID))
        return invalid(call, "Get takes an interface and a property");
    for (const struct property *p = menu ? menu_properties : item_properties; p->name; p++) {
        if (!is(p->name, name)) continue;
        DBusMessage *reply = bus.dbus_message_new_method_return(call);
        DBusMessageIter to;
        bus.dbus_message_iter_init_append(reply, &to);
        put_property(&to, t, menu, p);
        return reply;
    }
    return bus.dbus_message_new_error(call, DBUS_ERROR_UNKNOWN_PROPERTY, name);
}

static DBusMessage *get_all_properties(const struct tray *t, DBusMessage *call, bool menu) {
    DBusMessage *reply = bus.dbus_message_new_method_return(call);
    DBusMessageIter to, all, entry;
    bus.dbus_message_iter_init_append(reply, &to);
    open_in(&to, DBUS_TYPE_ARRAY, "{sv}", &all);
    for (const struct property *p = menu ? menu_properties : item_properties; p->name; p++) {
        open_in(&all, DBUS_TYPE_DICT_ENTRY, NULL, &entry);
        put_text(&entry, p->name);
        put_property(&entry, t, menu, p);
        close_in(&all, &entry);
    }
    close_in(&to, &all);
    return reply;
}

// --- Menu ------------------------------------------------------------------------------------
// Menu item n is labels[n - 1], and 0 is the menu itself. The menu never changes after open.

static bool is_action(const struct tray *t, int32_t item) {
    return item > 0 && item <= t->label_count && t->labels[item - 1][0];
}

// Writes the properties that differ from the protocol's defaults (enabled, visible).
static void put_menu_item_properties(DBusMessageIter *to, const struct tray *t, int32_t item) {
    const char *name = "type", *text = "separator";
    if (item == 0) name = "children-display", text = "submenu";
    else if (is_action(t, item)) name = "label", text = t->labels[item - 1];
    DBusMessageIter all, entry, value;
    open_in(to, DBUS_TYPE_ARRAY, "{sv}", &all);
    open_in(&all, DBUS_TYPE_DICT_ENTRY, NULL, &entry);
    put_text(&entry, name);
    open_in(&entry, DBUS_TYPE_VARIANT, "s", &value);
    put_text(&value, text);
    close_in(&entry, &value);
    close_in(&all, &entry);
    close_in(to, &all);
}

static void put_menu_item(DBusMessageIter *to, const struct tray *t, int32_t item, bool children) {
    DBusMessageIter node, list, child;
    open_in(to, DBUS_TYPE_STRUCT, NULL, &node);
    put(&node, DBUS_TYPE_INT32, &item);
    put_menu_item_properties(&node, t, item);
    open_in(&node, DBUS_TYPE_ARRAY, "v", &list);
    for (int32_t i = 1; children && item == 0 && i <= t->label_count; i++) {
        open_in(&list, DBUS_TYPE_VARIANT, "(ia{sv}av)", &child);
        put_menu_item(&child, t, i, false);
        close_in(&list, &child);
    }
    close_in(&node, &list);
    close_in(to, &node);
}

static DBusMessage *get_layout(const struct tray *t, DBusMessage *call) {
    int32_t parent, depth;
    if (!bus.dbus_message_get_args(call, NULL, DBUS_TYPE_INT32, &parent, DBUS_TYPE_INT32, &depth,
                                   DBUS_TYPE_INVALID)
        || parent < 0 || parent > t->label_count)
        return invalid(call, "GetLayout takes the id of a menu item and a depth");
    DBusMessage *reply = bus.dbus_message_new_method_return(call);
    DBusMessageIter to;
    bus.dbus_message_iter_init_append(reply, &to);
    put(&to, DBUS_TYPE_UINT32, &(uint32_t){1}); // the revision
    put_menu_item(&to, t, parent, depth != 0);
    return reply;
}

static void put_group_entry(DBusMessageIter *list, const struct tray *t, int32_t item) {
    DBusMessageIter entry;
    open_in(list, DBUS_TYPE_STRUCT, NULL, &entry);
    put(&entry, DBUS_TYPE_INT32, &item);
    put_menu_item_properties(&entry, t, item);
    close_in(list, &entry);
}

static DBusMessage *get_group_properties(const struct tray *t, DBusMessage *call) {
    const int32_t *items;
    int count;
    if (!bus.dbus_message_get_args(call, NULL, DBUS_TYPE_ARRAY, DBUS_TYPE_INT32, &items, &count,
                                   DBUS_TYPE_INVALID))
        return invalid(call, "GetGroupProperties takes a list of menu item ids");
    DBusMessage *reply = bus.dbus_message_new_method_return(call);
    DBusMessageIter to, list;
    bus.dbus_message_iter_init_append(reply, &to);
    open_in(&to, DBUS_TYPE_ARRAY, "(ia{sv})", &list);
    // An empty list asks for every item.
    for (int32_t i = 0; count == 0 && i <= t->label_count; i++) put_group_entry(&list, t, i);
    for (int i = 0; i < count; i++)
        if (items[i] >= 0 && items[i] <= t->label_count) put_group_entry(&list, t, items[i]);
    close_in(&to, &list);
    return reply;
}

static void push_event(struct tray *t, int32_t event) {
    if (t->event_count < sizeof t->events / sizeof *t->events) t->events[t->event_count++] = event;
}

// Reads the (id, event name) that starts the arguments of Event and each entry of EventGroup.
static bool read_menu_event(struct tray *t, DBusMessageIter *from) {
    int32_t item;
    const char *event;
    if (bus.dbus_message_iter_get_arg_type(from) != DBUS_TYPE_INT32) return false;
    bus.dbus_message_iter_get_basic(from, &item);
    bus.dbus_message_iter_next(from);
    if (bus.dbus_message_iter_get_arg_type(from) != DBUS_TYPE_STRING) return false;
    bus.dbus_message_iter_get_basic(from, &event);
    if (is(event, "clicked") && is_action(t, item)) push_event(t, item);
    return true;
}

static DBusMessage *menu_event(struct tray *t, DBusMessage *call) {
    DBusMessageIter from;
    bus.dbus_message_iter_init(call, &from);
    if (!read_menu_event(t, &from)) return invalid(call, "Event takes a menu item id and a name");
    return bus.dbus_message_new_method_return(call);
}

static DBusMessage *menu_event_group(struct tray *t, DBusMessage *call) {
    DBusMessageIter from, list, entry;
    if (!bus.dbus_message_iter_init(call, &from)
        || bus.dbus_message_iter_get_arg_type(&from) != DBUS_TYPE_ARRAY)
        return invalid(call, "EventGroup takes a list of events");
    bus.dbus_message_iter_recurse(&from, &list);
    while (bus.dbus_message_iter_get_arg_type(&list) == DBUS_TYPE_STRUCT) {
        bus.dbus_message_iter_recurse(&list, &entry);
        read_menu_event(t, &entry);
        bus.dbus_message_iter_next(&list);
    }
    DBusMessage *reply = bus.dbus_message_new_method_return(call);
    DBusMessageIter to, unknown;
    bus.dbus_message_iter_init_append(reply, &to);
    open_in(&to, DBUS_TYPE_ARRAY, "i", &unknown);
    close_in(&to, &unknown);
    return reply;
}

// --- Dispatch --------------------------------------------------------------------------------

#define PROPERTY_XML(name, signature)                                                              \
    "<property name='" name "' type='" signature "' access='read'/>"
// The New* signals announce changes instead of PropertiesChanged.
#define NO_CHANGE_SIGNAL_XML                                                                       \
    "<annotation name='org.freedesktop.DBus.Property.EmitsChangedSignal' value='false'/>"
#define IN(name, signature) "<arg name='" name "' type='" signature "' direction='in'/>"
#define OUT(name, signature) "<arg name='" name "' type='" signature "' direction='out'/>"
#define COMMON_XML                                                                                 \
    DBUS_INTROSPECT_1_0_XML_DOCTYPE_DECL_NODE                                                      \
    "<node><interface name='org.freedesktop.DBus.Properties'>"                                     \
    "<method name='Get'>" IN("interface", "s") IN("name", "s") OUT("value", "v") "</method>"       \
    "<method name='GetAll'>" IN("interface", "s") OUT("all", "a{sv}") "</method></interface>"

static const char item_xml[] = COMMON_XML
    "<interface name='" ITEM_INTERFACE "'>" NO_CHANGE_SIGNAL_XML ITEM_PROPERTIES(PROPERTY_XML)
    "<method name='Activate'>" IN("x", "i") IN("y", "i") "</method>"
    "<method name='SecondaryActivate'>" IN("x", "i") IN("y", "i") "</method>"
    "<method name='ContextMenu'>" IN("x", "i") IN("y", "i") "</method>"
    "<method name='Scroll'>" IN("delta", "i") IN("orientation", "s") "</method>"
    "<signal name='NewStatus'><arg name='status' type='s'/></signal>"
    "<signal name='NewToolTip'/></interface></node>";

static const char menu_xml[] = COMMON_XML
    "<interface name='" MENU_INTERFACE "'>" NO_CHANGE_SIGNAL_XML MENU_PROPERTIES(PROPERTY_XML)
    "<method name='GetLayout'>" IN("parent", "i") IN("depth", "i") IN("names", "as")
        OUT("revision", "u") OUT("layout", "(ia{sv}av)") "</method>"
    "<method name='GetGroupProperties'>" IN("ids", "ai") IN("names", "as")
        OUT("properties", "a(ia{sv})") "</method>"
    "<method name='Event'>" IN("id", "i") IN("event", "s") IN("data", "v") IN("time", "u")
        "</method>"
    "<method name='EventGroup'>" IN("events", "a(isvu)") OUT("unknown", "ai") "</method>"
    "<method name='AboutToShow'>" IN("id", "i") OUT("update", "b") "</method>"
    "</interface></node>";

static DBusMessage *answer(struct tray *t, DBusMessage *call) {
    bool menu = is(bus.dbus_message_get_path(call), MENU_PATH);
#define CALLED(interface, method) bus.dbus_message_is_method_call(call, interface, method)
    if (CALLED(DBUS_INTERFACE_PROPERTIES, "Get")) return get_property(t, call, menu);
    if (CALLED(DBUS_INTERFACE_PROPERTIES, "GetAll")) return get_all_properties(t, call, menu);
    if (CALLED(DBUS_INTERFACE_INTROSPECTABLE, "Introspect")) {
        DBusMessage *reply = bus.dbus_message_new_method_return(call);
        const char *xml = menu ? menu_xml : item_xml;
        bus.dbus_message_append_args(reply, DBUS_TYPE_STRING, &xml, DBUS_TYPE_INVALID);
        return reply;
    }
    if (!menu) {
        if (CALLED(ITEM_INTERFACE, "Activate")) push_event(t, ACTIVATED);
        else if (!CALLED(ITEM_INTERFACE, "SecondaryActivate")
                 && !CALLED(ITEM_INTERFACE, "ContextMenu") && !CALLED(ITEM_INTERFACE, "Scroll"))
            return NULL;
        return bus.dbus_message_new_method_return(call);
    }
    if (CALLED(MENU_INTERFACE, "GetLayout")) return get_layout(t, call);
    if (CALLED(MENU_INTERFACE, "GetGroupProperties")) return get_group_properties(t, call);
    if (CALLED(MENU_INTERFACE, "Event")) return menu_event(t, call);
    if (CALLED(MENU_INTERFACE, "EventGroup")) return menu_event_group(t, call);
    if (CALLED(MENU_INTERFACE, "AboutToShow")) {
        DBusMessage *reply = bus.dbus_message_new_method_return(call);
        bus.dbus_message_append_args(reply, DBUS_TYPE_BOOLEAN, &(dbus_bool_t){FALSE},
                                     DBUS_TYPE_INVALID);
        return reply;
    }
#undef CALLED
    return NULL;
}

static void send_message(struct tray *t, DBusMessage *message) {
    bus.dbus_connection_send(t->connection, message, NULL);
    bus.dbus_message_unref(message);
}

static DBusHandlerResult on_call(DBusConnection *connection, DBusMessage *call, void *data) {
    (void)connection;
    struct tray *t = data;
    if (bus.dbus_message_get_type(call) != DBUS_MESSAGE_TYPE_METHOD_CALL)
        return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
    DBusMessage *reply = answer(t, call);
    if (!reply) return DBUS_HANDLER_RESULT_NOT_YET_HANDLED; // libdbus answers "unknown method"
    if (bus.dbus_message_get_no_reply(call)) bus.dbus_message_unref(reply);
    else send_message(t, reply);
    return DBUS_HANDLER_RESULT_HANDLED;
}

// Calls a method that takes a name and maybe flags, without waiting for the answer.
static void call_with_name(struct tray *t, const char *service, const char *path,
                           const char *method, const uint32_t *flags) {
    DBusMessage *call = bus.dbus_message_new_method_call(service, path, service, method);
    const char *name = t->service;
    bus.dbus_message_append_args(call, DBUS_TYPE_STRING, &name, DBUS_TYPE_INVALID);
    if (flags) bus.dbus_message_append_args(call, DBUS_TYPE_UINT32, flags, DBUS_TYPE_INVALID);
    bus.dbus_message_set_no_reply(call, TRUE);
    bus.dbus_message_set_auto_start(call, FALSE);
    send_message(t, call);
}

static void register_item(struct tray *t) {
    call_with_name(t, WATCHER, "/StatusNotifierWatcher", "RegisterStatusNotifierItem", NULL);
}

// A bar that starts, or starts again, takes the watcher's name and knows no items yet.
static DBusHandlerResult on_signal(DBusConnection *connection, DBusMessage *message, void *data) {
    (void)connection;
    const char *name, *old_owner, *new_owner;
    if (bus.dbus_message_is_signal(message, DBUS_INTERFACE_DBUS, "NameOwnerChanged")
        && bus.dbus_message_get_args(message, NULL, DBUS_TYPE_STRING, &name, DBUS_TYPE_STRING,
                                     &old_owner, DBUS_TYPE_STRING, &new_owner, DBUS_TYPE_INVALID)
        && is(name, WATCHER) && new_owner[0])
        register_item(data);
    return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
}

// --- Interface for tray.blood ----------------------------------------------------------------

static void free_tray(struct tray *t) {
    if (t->connection) {
        bus.dbus_connection_close(t->connection); // the bar sees this and removes the icon
        bus.dbus_connection_unref(t->connection);
    }
    if (t->wake >= 0) close(t->wake);
    for (int32_t i = 0; i < t->label_count; i++) free(t->labels[i]);
    free(t->labels);
    free(t->title);
    free(t->status);
    free(t->new_status);
    free(t);
}

// The menu protocol reads "_" as the mark of an access key and "__" as the character.
static char *menu_label(const char *text) {
    char *label = malloc(2 * strlen(text) + 1), *to = label;
    for (; *text; text++) {
        if (*text == '_') *to++ = '_';
        *to++ = *text;
    }
    *to = 0;
    return label;
}

static bool connect_tray(struct tray *t, const char *address, char *reason, size_t reason_cap) {
    DBusError error;
    bus.dbus_error_init(&error);
    if (address[0]) {
        t->connection = bus.dbus_connection_open_private(address, &error);
        if (t->connection) bus.dbus_bus_register(t->connection, &error);
    } else {
        t->connection = bus.dbus_bus_get_private(DBUS_BUS_SESSION, &error);
    }
    bool ok = t->connection && !error.message;
    if (!ok) snprintf(reason, reason_cap, "%s", error.message ? error.message : "out of memory");
    bus.dbus_error_free(&error);
    return ok;
}

uint64_t lad_tray_open(const char *address, size_t address_len, const char *title,
                       size_t title_len, const char *menu, size_t menu_len, char *reason,
                       size_t reason_cap) {
    static const DBusObjectPathVTable handlers = {.message_function = on_call};
    pthread_once(&bus_once, load_bus);
    if (!bus_loaded) {
        snprintf(reason, reason_cap, "libdbus-1.so.3 could not be loaded");
        return 0;
    }
    struct tray *t = calloc(1, sizeof *t);
    t->title = strndup(title, title_len);
    t->status = strdup("");
    for (const char *at = menu; at < menu + menu_len; at += strlen(at) + 1) {
        t->labels = realloc(t->labels, (size_t)(t->label_count + 1) * sizeof *t->labels);
        t->labels[t->label_count++] = menu_label(at);
    }
    t->wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (t->wake < 0) {
        snprintf(reason, reason_cap, "eventfd: %s", strerror(errno));
        free_tray(t);
        return 0;
    }
    char *bus_address = strndup(address, address_len);
    bool connected = connect_tray(t, bus_address, reason, reason_cap);
    free(bus_address);
    if (!connected) {
        free_tray(t);
        return 0;
    }
    // By default libdbus ends the process when a session bus goes away.
    bus.dbus_connection_set_exit_on_disconnect(t->connection, FALSE);
    bus.dbus_connection_get_unix_fd(t->connection, &t->fd);
    bus.dbus_connection_add_filter(t->connection, on_signal, t, NULL);
    bus.dbus_connection_register_object_path(t->connection, ITEM_PATH, &handlers, t);
    bus.dbus_connection_register_object_path(t->connection, MENU_PATH, &handlers, t);

    pthread_mutex_lock(&trays_lock);
    t->id = ++last_id;
    t->next = trays;
    trays = t;
    pthread_mutex_unlock(&trays_lock);

    // The bus handles these in order, so no answer is needed: a watcher is either there now or
    // announced later.
    snprintf(t->service, sizeof t->service, "org.kde.StatusNotifierItem-%d-%d", (int)getpid(),
             (int)t->id);
    call_with_name(t, DBUS_SERVICE_DBUS, DBUS_PATH_DBUS, "RequestName",
                   &(uint32_t){DBUS_NAME_FLAG_DO_NOT_QUEUE});
    bus.dbus_bus_add_match(t->connection,
                           "type='signal',sender='org.freedesktop.DBus',"
                           "interface='org.freedesktop.DBus',member='NameOwnerChanged',"
                           "arg0='" WATCHER "'",
                           NULL);
    register_item(t);
    return (uint64_t)(uintptr_t)t;
}

static void send_signal(struct tray *t, const char *name, const char *text) {
    DBusMessage *signal = bus.dbus_message_new_signal(ITEM_PATH, ITEM_INTERFACE, name);
    if (text) bus.dbus_message_append_args(signal, DBUS_TYPE_STRING, &text, DBUS_TYPE_INVALID);
    send_message(t, signal);
}

// Takes over what other threads left. Returns whether the tray was stopped.
static bool take_requests(struct tray *t) {
    pthread_mutex_lock(&trays_lock);
    bool stopped = t->stopped, attention = t->new_attention;
    char *status = t->new_status;
    t->new_status = NULL;
    pthread_mutex_unlock(&trays_lock);
    if (status) {
        bool new_attention = attention != t->attention;
        free(t->status);
        t->status = status;
        t->attention = attention;
        send_signal(t, "NewToolTip", NULL);
        if (new_attention) send_signal(t, "NewStatus", item_status(t));
    }
    return stopped;
}

int32_t lad_tray_next(uint64_t tray) {
    struct tray *t = (struct tray *)(uintptr_t)tray;
    for (;;) {
        if (take_requests(t)) return STOPPED;
        if (t->event_count) {
            int32_t event = t->events[0];
            memmove(t->events, t->events + 1, --t->event_count * sizeof *t->events);
            return event;
        }
        if (bus.dbus_connection_get_dispatch_status(t->connection) != DBUS_DISPATCH_COMPLETE) {
            bus.dbus_connection_dispatch(t->connection);
            continue;
        }
        if (!bus.dbus_connection_get_is_connected(t->connection)) return LOST;
        bool unsent = bus.dbus_connection_has_messages_to_send(t->connection);
        struct pollfd fds[] = {
            {.fd = t->fd, .events = (short)(POLLIN | (unsent ? POLLOUT : 0))},
            {.fd = t->wake, .events = POLLIN},
        };
        poll(fds, 2, -1);
        if (fds[0].revents) bus.dbus_connection_read_write(t->connection, 0);
        if (fds[1].revents) eventfd_read(t->wake, &(eventfd_t){0});
    }
}

void lad_tray_close(uint64_t tray) {
    struct tray *t = (struct tray *)(uintptr_t)tray;
    pthread_mutex_lock(&trays_lock);
    struct tray **at = &trays;
    while (*at != t) at = &(*at)->next;
    *at = t->next;
    pthread_mutex_unlock(&trays_lock);
    free_tray(t);
}

uint64_t lad_tray_id(uint64_t tray) {
    return ((struct tray *)(uintptr_t)tray)->id;
}

void lad_tray_set_status(uint64_t id, bool attention, const char *text, size_t text_len) {
    pthread_mutex_lock(&trays_lock);
    for (struct tray *t = trays; t; t = t->next) {
        if (t->id != id) continue;
        free(t->new_status);
        t->new_status = strndup(text, text_len);
        t->new_attention = attention;
        eventfd_write(t->wake, 1);
    }
    pthread_mutex_unlock(&trays_lock);
}

void lad_tray_stop(uint64_t id) {
    pthread_mutex_lock(&trays_lock);
    for (struct tray *t = trays; t; t = t->next) {
        if (t->id != id) continue;
        t->stopped = true;
        eventfd_write(t->wake, 1);
    }
    pthread_mutex_unlock(&trays_lock);
}
