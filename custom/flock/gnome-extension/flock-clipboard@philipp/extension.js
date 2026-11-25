import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import { Extension } from 'resource:///org/gnome/shell/extensions/extension.js';

const MAX_BYTES = 16 * 1024 * 1024;

const SENSITIVE_MIMES = new Set([
  'x-kde-passwordManagerHint',
  'application/x-keepass',
  'org.freedesktop.portal.secret',
]);

const IFACE_XML = `
<node>
  <interface name="de.philipp.Flock.Clipboard">
    <method name="Set">
      <arg type="s" direction="in" name="mime"/>
      <arg type="ay" direction="in" name="data"/>
    </method>
    <signal name="Changed">
      <arg type="s" name="mime"/>
      <arg type="ay" name="data"/>
    </signal>
  </interface>
</node>`;

export default class FlockClipboardExtension extends Extension {
  enable() {
    this._ownedSource = null;
    this._selection = global.display.get_selection();

    this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE_XML, this);
    this._dbus.export(Gio.DBus.session, '/de/philipp/Flock/Clipboard');
    this._nameId = Gio.bus_own_name(
      Gio.BusType.SESSION,
      'de.philipp.Flock.Clipboard',
      Gio.BusNameOwnerFlags.REPLACE,
      null,
      null,
      null,
    );

    this._ownerChangedId = this._selection.connect(
      'owner-changed',
      (_selection, selectionType, selectionSource) => {
        if (selectionType !== Meta.SelectionType.SELECTION_CLIPBOARD)
          return;
        if (!selectionSource || selectionSource === this._ownedSource)
          return;
        this._readAndEmit();
      },
    );
  }

  disable() {
    if (this._ownerChangedId && this._selection) {
      this._selection.disconnect(this._ownerChangedId);
      this._ownerChangedId = 0;
    }
    if (this._nameId) {
      Gio.bus_unown_name(this._nameId);
      this._nameId = 0;
    }
    if (this._dbus) {
      this._dbus.unexport();
      this._dbus = null;
    }
    this._ownedSource = null;
    this._selection = null;
  }

  Set(mime, data) {
    if (!this._selection || !data || data.length === 0 || data.length > MAX_BYTES)
      return;
    const bytes = GLib.Bytes.new(data);
    const source = Meta.SelectionSourceMemory.new(mime, bytes);
    this._ownedSource = source;
    this._selection.set_owner(Meta.SelectionType.SELECTION_CLIPBOARD, source);
  }

  _readAndEmit() {
    const mimes = this._selection.get_mimetypes(Meta.SelectionType.SELECTION_CLIPBOARD);
    if (!mimes || mimes.length === 0)
      return;
    for (const m of mimes) {
      if (SENSITIVE_MIMES.has(m))
        return;
    }

    let mime = null;
    if (mimes.includes('image/png'))
      mime = 'image/png';
    else if (mimes.includes('text/plain;charset=utf-8'))
      mime = 'text/plain;charset=utf-8';
    else if (mimes.includes('text/plain'))
      mime = 'text/plain';
    else
      return;

    const stream = Gio.MemoryOutputStream.new_resizable();
    this._selection.transfer_async(
      Meta.SelectionType.SELECTION_CLIPBOARD,
      mime,
      MAX_BYTES,
      stream,
      null,
      (sel, res) => {
        try {
          sel.transfer_finish(res);
          stream.close(null);
          const bytes = stream.steal_as_bytes();
          const data = bytes.toArray();
          if (data.length === 0 || data.length > MAX_BYTES || !this._dbus)
            return;
          this._dbus.emit_signal('Changed', new GLib.Variant('(say)', [mime, data]));
        } catch (e) {
          logError(e, 'flock-clipboard: failed reading selection');
        }
      },
    );
  }
}
