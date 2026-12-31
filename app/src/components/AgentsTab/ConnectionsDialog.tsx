import { Contact2, Pencil, Phone, Plus, RefreshCw, Send, Trash2 } from 'lucide-react';
import { type ReactNode, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useToast } from '@/components/ui/use-toast';
import type {
  CrmConnection,
  CrmConnectionCreate,
  CrmKind,
  DialFormat,
  PhoneLine,
  PhoneLineConfig,
  PhoneLineCreate,
  PhoneLineKind,
} from '@/lib/api/types';
import {
  useCrmConnections,
  useCrmMutations,
  usePhoneLineMutations,
  usePhoneLines,
} from '@/lib/hooks/useConnections';
import { useVoiceAgents } from '@/lib/hooks/useVoiceAgents';
import { cn } from '@/lib/utils/cn';

const NOBODY = 'nobody';

const DIAL_FORMATS: Record<DialFormat, string> = {
  plus: '+44 20 7946 0000',
  digits: '44 20 7946 0000',
  double_zero: '0044 20 7946 0000',
  as_is: 'Exactly as saved on the contact',
};

const STATE_META: Record<PhoneLine['state'], { label: string; dot: string }> = {
  ready: { label: 'Connected', dot: 'bg-emerald-400' },
  connecting: { label: 'Connecting', dot: 'bg-amber-400 animate-pulse' },
  error: { label: 'Not connected', dot: 'bg-red-400' },
  off: { label: 'Off', dot: 'bg-muted-foreground/40' },
};

const errorText = (err: unknown) => (err instanceof Error ? err.message : String(err));
const orNull = (v: string | null | undefined) => (v?.trim() ? v.trim() : null);

export function ConnectionsDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Connections</DialogTitle>
          <DialogDescription>
            The phone systems your agents call through, and the CRMs they report to.
          </DialogDescription>
        </DialogHeader>
        <div className="space-y-8">
          <PhoneLines live={open} />
          <CrmConnections live={open} />
        </div>
      </DialogContent>
    </Dialog>
  );
}

// ── Phone lines ────────────────────────────────────────────────────────

const EMPTY_LINE: PhoneLineCreate = {
  name: '',
  kind: 'threecx',
  enabled: true,
  config: {
    pbx_url: '',
    route_point: '',
    server: '',
    port: 5060,
    username: '',
    register_with_server: true,
    local_port: 0,
    rtp_port_min: 0,
    rtp_port_max: 0,
    allowed_addresses: [],
    country_code: '',
    dial_format: 'plus',
    dial_prefix: '',
    ring_timeout_s: 35,
  },
  secret: '',
  max_calls: 2,
  inbound_agent_id: null,
  fallback_destination: '',
};

function PhoneLines({ live }: { live: boolean }) {
  const { toast } = useToast();
  const { data: lines, error } = usePhoneLines(live);
  const { data: agents } = useVoiceAgents();
  const { remove, reconnect } = usePhoneLineMutations();
  const [editing, setEditing] = useState<PhoneLine | 'new' | null>(null);

  const act = async (action: Promise<unknown>, title: string) => {
    try {
      await action;
    } catch (err) {
      toast({ title, description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <Group
      icon={Phone}
      title="Phone lines"
      action={
        editing === null && (
          <Button size="sm" variant="outline" onClick={() => setEditing('new')}>
            <Plus className="h-4 w-4" /> Add phone line
          </Button>
        )
      }
    >
      {error && <p className="text-sm text-destructive">{errorText(error)}</p>}
      {editing !== null && (
        <PhoneLineForm
          initial={editing === 'new' ? null : editing}
          onDone={() => setEditing(null)}
        />
      )}
      {editing === null && lines?.length === 0 && (
        <Empty>Connect 3CX or any SIP phone system so agents can make and answer calls.</Empty>
      )}
      {editing === null &&
        lines?.map((line) => {
          const state = STATE_META[line.state];
          const answers = agents?.find((a) => a.id === line.inbound_agent_id);
          return (
            <Row
              key={line.id}
              dot={state.dot}
              title={line.name}
              status={
                line.active_calls ? `${line.active_calls} of ${line.max_calls} in use` : state.label
              }
              detail={
                <>
                  {line.kind === 'threecx' ? '3CX' : 'SIP'} ·{' '}
                  {answers ? `${answers.name} answers` : 'nobody answers incoming calls'}
                </>
              }
              problem={line.state === 'error' ? line.detail : null}
            >
              {line.enabled && (
                <IconButton
                  icon={RefreshCw}
                  label="Reconnect"
                  onClick={() => act(reconnect.mutateAsync(line.id), 'Could not reconnect')}
                />
              )}
              <IconButton icon={Pencil} label="Edit" onClick={() => setEditing(line)} />
              <IconButton
                icon={Trash2}
                label="Delete"
                onClick={() => act(remove.mutateAsync(line.id), 'Could not delete the line')}
              />
            </Row>
          );
        })}
    </Group>
  );
}

function PhoneLineForm({ initial, onDone }: { initial: PhoneLine | null; onDone: () => void }) {
  const { toast } = useToast();
  const { data: agents } = useVoiceAgents();
  const { save } = usePhoneLineMutations();
  const [form, setForm] = useState<PhoneLineCreate>(() =>
    initial ? { ...EMPTY_LINE, ...initial, secret: '' } : EMPTY_LINE,
  );
  const [advanced, setAdvanced] = useState(false);
  const set = (change: Partial<PhoneLineCreate>) => setForm((f) => ({ ...f, ...change }));
  const config = form.config;
  const setConfig = (change: Partial<PhoneLineConfig>) =>
    setForm((f) => ({ ...f, config: { ...f.config, ...change } }));
  const is3cx = form.kind === 'threecx';
  const answering = (agents ?? []).filter((a) => a.mode !== 'outbound_sales');

  const submit = async () => {
    const { name, kind, enabled, secret, max_calls, inbound_agent_id } = form;
    const data = {
      name: name.trim(),
      enabled,
      max_calls,
      inbound_agent_id: inbound_agent_id ?? null,
      fallback_destination: orNull(form.fallback_destination),
      ...(secret ? { secret } : {}),
      config: {
        ...config,
        pbx_url: orNull(config.pbx_url),
        route_point: orNull(config.route_point),
        server: orNull(config.server),
        domain: orNull(config.domain),
        username: orNull(config.username),
        auth_username: orNull(config.auth_username),
        public_address: orNull(config.public_address),
        country_code: orNull(config.country_code)?.replace(/^(\+|00)/, '') ?? null,
        dial_prefix: orNull(config.dial_prefix),
      },
    };
    try {
      await save.mutateAsync(
        initial ? { id: initial.id, data } : { data: { ...data, kind } as PhoneLineCreate },
      );
      onDone();
    } catch (err) {
      toast({
        title: 'Could not save the phone line',
        description: errorText(err),
        variant: 'destructive',
      });
    }
  };

  return (
    <FormBox onCancel={onDone} onSubmit={submit} busy={save.isPending} disabled={!form.name.trim()}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Phone system">
          <Select
            value={form.kind}
            disabled={!!initial}
            onValueChange={(v) => set({ kind: v as PhoneLineKind })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="threecx">3CX</SelectItem>
              <SelectItem value="sip">SIP (any other phone system)</SelectItem>
            </SelectContent>
          </Select>
        </Field>
        <Field label="Name">
          <Input
            value={form.name}
            onChange={(e) => set({ name: e.target.value })}
            placeholder="Main office"
          />
        </Field>
        {is3cx ? (
          <>
            <Field label="3CX web address">
              <Input
                value={config.pbx_url ?? ''}
                onChange={(e) => setConfig({ pbx_url: e.target.value })}
                placeholder="https://your-company.3cx.eu"
              />
            </Field>
            <Field label="Client ID">
              <Input
                value={config.route_point ?? ''}
                onChange={(e) => setConfig({ route_point: e.target.value })}
                placeholder="voiceagent"
              />
            </Field>
          </>
        ) : (
          <>
            <Field label="Server">
              <Input
                value={config.server ?? ''}
                onChange={(e) => setConfig({ server: e.target.value })}
                placeholder="pbx.example.com"
              />
            </Field>
            <Field label="Extension or user name">
              <Input
                value={config.username ?? ''}
                onChange={(e) => setConfig({ username: e.target.value })}
                placeholder="601"
              />
            </Field>
          </>
        )}
        <Field label={is3cx ? 'API key' : 'Password'}>
          <Input
            type="password"
            autoComplete="new-password"
            value={form.secret ?? ''}
            onChange={(e) => set({ secret: e.target.value })}
            placeholder={initial?.has_secret ? 'Saved. Type to replace it.' : ''}
          />
        </Field>
        <Field label="Calls at the same time">
          <Input
            type="number"
            min={1}
            max={50}
            value={form.max_calls}
            onChange={(e) => set({ max_calls: Number(e.target.value) })}
          />
        </Field>
      </div>
      {is3cx && (
        <p className="text-xs text-muted-foreground">
          In 3CX, open Admin → Integrations → API, add a client with Call Control API access, and
          copy its Client ID and key here. 3CX shows the key only once.
        </p>
      )}

      <div className="grid grid-cols-2 gap-3">
        <Field label="Incoming calls are answered by">
          <Select
            value={form.inbound_agent_id ?? NOBODY}
            onValueChange={(v) => set({ inbound_agent_id: v === NOBODY ? null : v })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NOBODY}>Nobody (outgoing only)</SelectItem>
              {answering.map((a) => (
                <SelectItem key={a.id} value={a.id}>
                  {a.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field label="If no agent is free, send callers to">
          <Input
            value={form.fallback_destination ?? ''}
            onChange={(e) => set({ fallback_destination: e.target.value })}
            placeholder="Extension, e.g. 100"
          />
        </Field>
        <Field label="Your country code">
          <Input
            value={config.country_code ?? ''}
            onChange={(e) => setConfig({ country_code: e.target.value })}
            placeholder="44"
          />
        </Field>
        <Field label="Dial numbers like">
          <Select
            value={config.dial_format}
            onValueChange={(v) => setConfig({ dial_format: v as DialFormat })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {(Object.keys(DIAL_FORMATS) as DialFormat[]).map((f) => (
                <SelectItem key={f} value={f}>
                  {DIAL_FORMATS[f]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
      </div>

      <button
        type="button"
        className="text-xs text-muted-foreground underline underline-offset-4"
        aria-expanded={advanced}
        onClick={() => setAdvanced(!advanced)}
      >
        {advanced ? 'Fewer settings' : 'More settings'}
      </button>
      {advanced && (
        <div className="grid grid-cols-2 gap-3">
          <Field label="Digits to dial first for an outside line">
            <Input
              value={config.dial_prefix ?? ''}
              onChange={(e) => setConfig({ dial_prefix: e.target.value })}
              placeholder="9"
            />
          </Field>
          <Field label="Give up ringing after (seconds)">
            <Input
              type="number"
              min={10}
              max={120}
              value={config.ring_timeout_s}
              onChange={(e) => setConfig({ ring_timeout_s: Number(e.target.value) })}
            />
          </Field>
          {!is3cx && (
            <>
              <Field label="Server port (UDP)">
                <Input
                  type="number"
                  value={config.port}
                  onChange={(e) => setConfig({ port: Number(e.target.value) })}
                />
              </Field>
              <Field label="SIP domain, if different from the server">
                <Input
                  value={config.domain ?? ''}
                  onChange={(e) => setConfig({ domain: e.target.value })}
                />
              </Field>
              <Field label="Login ID, if different from the user name">
                <Input
                  value={config.auth_username ?? ''}
                  onChange={(e) => setConfig({ auth_username: e.target.value })}
                />
              </Field>
              <Field label="This server’s public IP address, if behind a router">
                <Input
                  value={config.public_address ?? ''}
                  onChange={(e) => setConfig({ public_address: e.target.value })}
                />
              </Field>
              <Field label="Audio ports (first and last, 0 for any)">
                <div className="flex gap-2">
                  <Input
                    type="number"
                    aria-label="First audio port"
                    value={config.rtp_port_min}
                    onChange={(e) => setConfig({ rtp_port_min: Number(e.target.value) })}
                  />
                  <Input
                    type="number"
                    aria-label="Last audio port"
                    value={config.rtp_port_max}
                    onChange={(e) => setConfig({ rtp_port_max: Number(e.target.value) })}
                  />
                </div>
              </Field>
              <Field label="Local SIP port (0 for any)">
                <Input
                  type="number"
                  value={config.local_port}
                  onChange={(e) => setConfig({ local_port: Number(e.target.value) })}
                />
              </Field>
              <CheckRow
                id="line-register"
                checked={config.register_with_server}
                onChange={(v) => setConfig({ register_with_server: v })}
                label="Sign in to the server so it can send calls here"
              />
            </>
          )}
        </div>
      )}
      <CheckRow
        id="line-enabled"
        checked={form.enabled}
        onChange={(v) => set({ enabled: v })}
        label="Line is switched on"
      />
    </FormBox>
  );
}

// ── CRM ────────────────────────────────────────────────────────────────

const EMPTY_CRM: CrmConnectionCreate = {
  name: '',
  kind: 'api',
  enabled: true,
  base_url: '',
  secret: '',
  config: { auth: 'header', header_name: 'x-api-key', source: 'AI voice agent' },
};

function CrmConnections({ live }: { live: boolean }) {
  const { toast } = useToast();
  const { data: connections, error } = useCrmConnections(live);
  const { remove, test, retry } = useCrmMutations();
  const [editing, setEditing] = useState<CrmConnection | 'new' | null>(null);

  const runTest = async (id: string) => {
    try {
      const r = await test.mutateAsync(id);
      toast({
        title: r.ok ? 'The CRM answered' : 'The CRM connection does not work yet',
        description: r.detail,
        variant: r.ok ? undefined : 'destructive',
      });
    } catch (err) {
      toast({ title: 'Test failed', description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <Group
      icon={Contact2}
      title="CRM"
      action={
        editing === null && (
          <Button size="sm" variant="outline" onClick={() => setEditing('new')}>
            <Plus className="h-4 w-4" /> Add CRM
          </Button>
        )
      }
    >
      {error && <p className="text-sm text-destructive">{errorText(error)}</p>}
      {editing !== null && (
        <CrmForm
          initial={editing === 'new' ? null : editing}
          onDone={(saved) => {
            setEditing(null);
            if (saved) void runTest(saved.id);
          }}
        />
      )}
      {editing === null && connections?.length === 0 && (
        <Empty>
          Connect a CRM so agents know who is calling, who to call, and can file every call.
        </Empty>
      )}
      {editing === null &&
        connections?.map((c) => {
          const waiting = c.pending + c.failed;
          return (
            <Row
              key={c.id}
              dot={
                !c.enabled
                  ? STATE_META.off.dot
                  : c.last_error
                    ? STATE_META.error.dot
                    : c.last_ok_at
                      ? STATE_META.ready.dot
                      : STATE_META.off.dot
              }
              title={c.name}
              status={
                !c.enabled
                  ? 'Off'
                  : c.last_error
                    ? 'Not working'
                    : c.last_ok_at
                      ? 'Connected'
                      : 'Not used yet'
              }
              detail={
                <>
                  {c.kind === 'api' ? 'Two-way' : 'Sends calls only'} · {c.base_url}
                  {waiting > 0 && ` · ${waiting} call${waiting === 1 ? '' : 's'} not delivered`}
                </>
              }
              problem={c.enabled ? c.last_error : null}
            >
              {waiting > 0 && (
                <IconButton
                  icon={Send}
                  label="Send undelivered calls now"
                  onClick={async () => {
                    try {
                      const r = await retry.mutateAsync(c.id);
                      toast({ title: `Sending ${r.queued} call${r.queued === 1 ? '' : 's'}` });
                    } catch (err) {
                      toast({
                        title: 'Could not resend',
                        description: errorText(err),
                        variant: 'destructive',
                      });
                    }
                  }}
                />
              )}
              <IconButton icon={RefreshCw} label="Test" onClick={() => runTest(c.id)} />
              <IconButton icon={Pencil} label="Edit" onClick={() => setEditing(c)} />
              <IconButton
                icon={Trash2}
                label="Delete"
                onClick={async () => {
                  try {
                    await remove.mutateAsync(c.id);
                  } catch (err) {
                    toast({
                      title: 'Could not delete the connection',
                      description: errorText(err),
                      variant: 'destructive',
                    });
                  }
                }}
              />
            </Row>
          );
        })}
    </Group>
  );
}

function CrmForm({
  initial,
  onDone,
}: {
  initial: CrmConnection | null;
  onDone: (saved?: CrmConnection) => void;
}) {
  const { toast } = useToast();
  const { save } = useCrmMutations();
  const [form, setForm] = useState<CrmConnectionCreate>(() =>
    initial
      ? {
          name: initial.name,
          kind: initial.kind,
          enabled: initial.enabled,
          base_url: initial.base_url,
          config: initial.config,
          secret: '',
        }
      : EMPTY_CRM,
  );
  const set = (change: Partial<CrmConnectionCreate>) => setForm((f) => ({ ...f, ...change }));
  const twoWay = form.kind === 'api';

  const submit = async () => {
    const { secret, ...rest } = form;
    const data = {
      ...rest,
      name: rest.name.trim(),
      base_url: rest.base_url.trim(),
      ...(secret ? { secret } : {}),
    };
    try {
      onDone(await save.mutateAsync({ id: initial?.id, data }));
    } catch (err) {
      toast({
        title: 'Could not save the CRM connection',
        description: errorText(err),
        variant: 'destructive',
      });
    }
  };

  return (
    <FormBox
      onCancel={() => onDone()}
      onSubmit={submit}
      busy={save.isPending}
      disabled={!form.name.trim() || !form.base_url.trim()}
    >
      <div className="grid grid-cols-2 gap-3">
        <Field label="Type">
          <Select value={form.kind} onValueChange={(v) => set({ kind: v as CrmKind })}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="api">Two-way (voice agent API)</SelectItem>
              <SelectItem value="lead_intake">Send finished calls to a lead form</SelectItem>
            </SelectContent>
          </Select>
        </Field>
        <Field label="Name">
          <Input
            value={form.name}
            onChange={(e) => set({ name: e.target.value })}
            placeholder="Our CRM"
          />
        </Field>
        <Field label="Address">
          <Input
            value={form.base_url}
            onChange={(e) => set({ base_url: e.target.value })}
            placeholder={
              twoWay ? 'https://crm.example.com/api/voice-agent' : 'https://crm.example.com/leads'
            }
          />
        </Field>
        <Field label={form.config.auth === 'hmac' && !twoWay ? 'Signing secret' : 'Key'}>
          <Input
            type="password"
            autoComplete="new-password"
            value={form.secret ?? ''}
            onChange={(e) => set({ secret: e.target.value })}
            placeholder={initial?.has_secret ? 'Saved. Type to replace it.' : ''}
          />
        </Field>
        {!twoWay && (
          <>
            <Field label="How the key is sent">
              <Select
                value={form.config.auth}
                onValueChange={(v) =>
                  set({ config: { ...form.config, auth: v as CrmConnection['config']['auth'] } })
                }
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="header">In a header</SelectItem>
                  <SelectItem value="hmac">As an HMAC-SHA256 signature</SelectItem>
                  <SelectItem value="none">No key</SelectItem>
                </SelectContent>
              </Select>
            </Field>
            <Field label="Header name">
              <Input
                value={form.config.header_name}
                disabled={form.config.auth === 'none'}
                onChange={(e) =>
                  set({ config: { ...form.config, header_name: e.target.value.trim() } })
                }
              />
            </Field>
          </>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        {twoWay
          ? 'The CRM looks callers up, supplies the call list, approves each call before it is dialled, and receives the result. If it can’t be reached, nobody is called.'
          : 'Each finished call is posted as a lead. The CRM can’t tell the agent who is calling or stop a call.'}
      </p>
      <CheckRow
        id="crm-enabled"
        checked={form.enabled}
        onChange={(v) => set({ enabled: v })}
        label="Connection is switched on"
      />
    </FormBox>
  );
}

// ── Pieces ─────────────────────────────────────────────────────────────

function Group({
  icon: Icon,
  title,
  action,
  children,
}: {
  icon: typeof Phone;
  title: string;
  action: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="space-y-3">
      <div className="flex items-center gap-2 min-h-9">
        <Icon className="h-4 w-4 text-muted-foreground" />
        <h3 className="font-medium">{title}</h3>
        <div className="ml-auto">{action}</div>
      </div>
      {children}
    </section>
  );
}

function Row({
  dot,
  title,
  status,
  detail,
  problem,
  children,
}: {
  dot: string;
  title: string;
  status: string;
  detail: ReactNode;
  problem: string | null;
  children: ReactNode;
}) {
  return (
    <div className="rounded-lg border border-border p-3 flex items-start gap-3">
      <span className={cn('mt-1.5 h-2 w-2 rounded-full shrink-0', dot)} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="font-medium truncate">{title}</span>
          <span className="text-xs text-muted-foreground shrink-0">{status}</span>
        </div>
        <div className="text-xs text-muted-foreground break-words">{detail}</div>
        {problem && <div className="text-xs text-destructive mt-1 break-words">{problem}</div>}
      </div>
      <div className="flex shrink-0">{children}</div>
    </div>
  );
}

function IconButton({
  icon: Icon,
  label,
  onClick,
}: {
  icon: typeof Phone;
  label: string;
  onClick: () => void;
}) {
  return (
    <Button
      size="icon"
      variant="ghost"
      className="h-8 w-8 text-muted-foreground"
      title={label}
      aria-label={label}
      onClick={onClick}
    >
      <Icon className="h-4 w-4" />
    </Button>
  );
}

function FormBox({
  onSubmit,
  onCancel,
  busy,
  disabled,
  children,
}: {
  onSubmit: () => void;
  onCancel: () => void;
  busy: boolean;
  disabled: boolean;
  children: ReactNode;
}) {
  return (
    <form
      className="rounded-lg border border-border p-4 space-y-4"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      {children}
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <Button type="submit" disabled={busy || disabled}>
          Save
        </Button>
      </div>
    </form>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label className="text-xs text-muted-foreground">{label}</Label>
      {children}
    </div>
  );
}

function CheckRow({
  id,
  checked,
  onChange,
  label,
}: {
  id: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <div className="flex items-start gap-2 text-sm">
      <Checkbox id={id} checked={checked} onCheckedChange={onChange} className="mt-0.5" />
      <label htmlFor={id} className="cursor-pointer leading-snug">
        {label}
      </label>
    </div>
  );
}

function Empty({ children }: { children: ReactNode }) {
  return (
    <p className="text-sm text-muted-foreground rounded-lg border border-dashed border-border p-4 text-center">
      {children}
    </p>
  );
}
