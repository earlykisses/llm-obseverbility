# NimbusNotes Customer Handbook (fictional sample data)

NimbusNotes is a fictional note-taking SaaS used as sample data for this RAG project.
Replace this folder's contents with your own PDFs, Markdown or text files.

## Plans and pricing

NimbusNotes has three plans. The Free plan costs nothing and includes up to 200 notes and 1 GB of storage.
The Pro plan costs 8 USD per user per month (or 80 USD per user per year) and includes unlimited notes,
50 GB of storage and offline mode. The Team plan costs 15 USD per user per month, requires a minimum of
3 users, and adds shared workspaces, admin controls and single sign-on (SSO).

Students with a valid university email get 50% off the Pro plan for up to 2 years.

## Refund policy

Annual subscriptions can be refunded in full within 30 days of purchase. Monthly subscriptions are not
refundable, but you can cancel at any time and keep access until the end of the current billing period.
Refunds are processed to the original payment method within 5 to 7 business days.

## Data retention and deletion

When an account is deleted, notes are moved to a recovery state for 14 days, during which the owner can
restore them from Settings > Account > Restore. After 14 days all data is permanently erased from primary
storage, and backups are purged within 35 days. Deleted individual notes stay in Trash for 30 days.

## Security

All data is encrypted at rest with AES-256 and in transit with TLS 1.3. NimbusNotes is SOC 2 Type II
certified. Two-factor authentication (2FA) is available on all plans and can be enforced by admins on the
Team plan. SSO supports SAML 2.0 with Okta, Azure AD and Google Workspace, and is only available on the
Team plan.

## Offline mode and sync

Offline mode is available on Pro and Team plans for the desktop and mobile apps. Changes made offline sync
automatically when the device reconnects. If the same note is edited on two devices while offline,
NimbusNotes keeps both versions and marks the newer one as a "conflict copy".

## Limits

The maximum attachment size is 25 MB on Free and 250 MB on Pro and Team. The web app supports the latest
two versions of Chrome, Firefox, Edge and Safari.

## Support

Free plan users get community forum support. Pro users get email support with a 48-hour response target.
Team plan users get priority email and chat support with a 4-hour response target during business hours
(Monday to Friday, 9:00 to 18:00 IST).
